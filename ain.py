import asyncio
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

print("SCRIPT DIR =", BASE_DIR)
print("ENV PATH =", ENV_PATH)
print("ENV EXISTS =", ENV_PATH.exists())

load_dotenv(dotenv_path=ENV_PATH)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
LLM_URL = os.getenv("LLM_URL", "").strip()
API_KEY = os.getenv("API_KEY", "").strip()
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.5-pro").strip()



MAX_FILE_SIZE = 20 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("Не задан TELEGRAM_BOT_TOKEN")


def read_table(file_path: Path) -> pd.DataFrame:
    ext = file_path.suffix.lower()

    if ext == ".csv":
        for encoding in ("utf-8", "utf-8-sig", "cp1251"):
            try:
                return pd.read_csv(file_path, encoding=encoding, sep=None, engine="python")
            except Exception:
                pass
        raise ValueError("Не удалось прочитать CSV")

    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)

    raise ValueError("Неподдерживаемый формат файла")


def safe_to_string(value) -> str:
    try:
        return str(value)
    except Exception:
        return ""


def build_stats(df: pd.DataFrame) -> str:
    rows, cols = df.shape

    columns_preview = ", ".join(map(safe_to_string, df.columns[:30]))
    if len(df.columns) > 30:
        columns_preview += ", ..."

    dtypes_text = "\n".join(
        f"- {safe_to_string(col)}: {safe_to_string(dtype)}"
        for col, dtype in df.dtypes.items()
    )

    missing = df.isna().sum()
    missing_lines = []
    for col, count in missing.items():
        if int(count) > 0:
            missing_lines.append(f"- {safe_to_string(col)}: {int(count)}")
    missing_text = "\n".join(missing_lines) if missing_lines else "Нет"

    duplicates = int(df.duplicated().sum())

    numeric_df = df.select_dtypes(include="number")
    if not numeric_df.empty:
        numeric_stats = numeric_df.describe().round(2).to_string()
    else:
        numeric_stats = "Нет числовых колонок"

    sample = df.head(5).copy()
    sample = sample.fillna("")
    sample = sample.astype(str)

    if sample.shape[1] > 10:
        sample = sample.iloc[:, :10]

    sample_text = sample.to_string(index=False)

    return f"""
Строк: {rows}
Столбцов: {cols}

Колонки:
{columns_preview}

Типы данных:
{dtypes_text}

Пропуски:
{missing_text}

Дубликаты строк:
{duplicates}

Числовая статистика:
{numeric_stats}

Первые 5 строк:
{sample_text}
""".strip()


def ask_llm(stats_text: str, user_task: str) -> str:
    system_prompt = "Ты аналитик данных. Отвечай кратко, понятно и по-русски."
    user_prompt = f"""
Ниже краткая статистика по таблице.

Задача пользователя:
{user_task}

Статистика:
{stats_text}

Сделай ответ по-русски в 4 пунктах:
1. Что содержат данные
2. Основные наблюдения
3. Возможные проблемы в данных
4. Краткий вывод

Не выдумывай факты, которых нет в статистике.
""".strip()

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.3,
        "max_tokens": 1200,
    }

    response = requests.post(
        f"{LLM_URL}/api/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=120,
    )

    if not response.ok:
        raise RuntimeError(
            f"Ошибка LLM API: {response.status_code}\n{response.text[:500]}"
        )

    data = response.json()

    try:
        content = data["choices"][0]["message"]["content"]
    except Exception:
        raise RuntimeError(f"Неожиданный ответ API: {data}")

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif item.get("type") == "text" and "content" in item:
                    parts.append(str(item["content"]))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()

    return str(content).strip()


async def send_long_message(message: Message, text: str) -> None:
    limit = 4000
    for i in range(0, len(text), limit):
        await message.answer(text[i:i + limit])


dp = Dispatcher()


@dp.message(CommandStart())
async def start_handler(message: Message) -> None:
    await message.answer(
        "Привет.\n"
        "Пришли CSV/XLSX/XLS файлом.\n"
        "В подписи к файлу можешь написать задачу.\n\n"
        "Пример:\n"
        "Сделай краткий анализ продаж"
    )


@dp.message(F.document)
async def document_handler(message: Message) -> None:
    document = message.document
    if not document:
        await message.answer("Файл не найден.")
        return

    file_name = document.file_name or "table"
    ext = Path(file_name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        await message.answer("Поддерживаются только CSV, XLSX, XLS.")
        return

    if document.file_size and document.file_size > MAX_FILE_SIZE:
        await message.answer("Файл слишком большой. Максимум 20 МБ.")
        return

    user_task = (message.caption or "").strip()
    if not user_task:
        user_task = "Сделай краткий анализ данных"

    await message.answer("Файл получен. Анализирую...")

    try:
        with TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / file_name

            await message.bot.download(document, destination=file_path)

            df = await asyncio.to_thread(read_table, file_path)
            stats_text = await asyncio.to_thread(build_stats, df)

            await send_long_message(message, "Краткая статистика:\n\n" + stats_text)

            llm_answer = await asyncio.to_thread(ask_llm, stats_text, user_task)
            await send_long_message(message, llm_answer)

    except Exception as e:
        logging.exception("Ошибка обработки файла")
        await message.answer(f"Ошибка: {e}")


@dp.message(F.text)
async def text_handler(message: Message) -> None:
    await message.answer("Пришли файл CSV/XLSX/XLS документом.")


async def main() -> None:
    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())