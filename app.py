import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Optional

from aiogram import Bot, Dispatcher
from aiogram.filters import CommandStart
from aiogram.types import KeyboardButton, Message, ReplyKeyboardMarkup, WebAppInfo
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import numpy as np
from pydantic import BaseModel, Field
import uvicorn

# ==========================================
# SOZLAMALAR
# ==========================================
BOT_TOKEN = os.getenv("BOT_TOKEN", "8661210283:AAFwStwMj_BoNEplMaHYVQgsR98I_rnL8fk").strip()
WEBAPP_URL = os.getenv("WEBAPP_URL", "https://raschbot-1-7hoo.onrender.com").strip()
TEACHER_IDS: set[int] = {8732270576}

TOTAL_QUESTIONS = 45
MCQ_COUNT = 35          # 1-35 savollar variantli (A, B, C, D); 36-45 savollar yozma
MAX_SCORE = 75.0
MAX_ITEM_WEIGHT = 6.5   # 1 ta qiyin savolga maksimal ball limiti
MIN_ITEM_WEIGHT = 1.0   # Baland ball qiyinlashmasligi uchun minimal baza og'irlik
VALID_OPTIONS = {"A", "B", "C", "D"}

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "rasch_webapp.db"
WEBAPP_PATH = BASE_DIR / "webapp.html"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


# ==========================================
# BAZA (SQLite) + MIGRATSIYA
# ==========================================
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
conn.row_factory = sqlite3.Row
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS tests (
    code TEXT PRIMARY KEY,
    creator_id INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL DEFAULT '',
    expires_at TEXT,
    closed_at TEXT,
    answers_json TEXT NOT NULL,
    sources_json TEXT NOT NULL
)
""")

cur.execute("""
CREATE TABLE IF NOT EXISTS submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    test_code TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    full_name TEXT NOT NULL,
    answers_json TEXT NOT NULL,
    binary_json TEXT NOT NULL,
    UNIQUE(test_code, user_id)
)
""")

# Eski bazalar uchun ustunlarni xavfsiz qo'shish
existing_cols = {row["name"] for row in cur.execute("PRAGMA table_info(tests)").fetchall()}
migrations = {
    "creator_id": "ALTER TABLE tests ADD COLUMN creator_id INTEGER NOT NULL DEFAULT 0",
    "status": "ALTER TABLE tests ADD COLUMN status TEXT NOT NULL DEFAULT 'active'",
    "created_at": "ALTER TABLE tests ADD COLUMN created_at TEXT NOT NULL DEFAULT ''",
    "expires_at": "ALTER TABLE tests ADD COLUMN expires_at TEXT",
    "closed_at": "ALTER TABLE tests ADD COLUMN closed_at TEXT",
}
for col, sql in migrations.items():
    if col not in existing_cols:
        cur.execute(sql)
conn.commit()


def _get_test_and_sync_status(code: str) -> sqlite3.Row:
    clean_code = code.strip().upper()
    row = cur.execute("SELECT * FROM tests WHERE code = ?", (clean_code,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Bunday test kodi topilmadi")

    status = row["status"] or "active"
    expires_dt = _parse_iso(row["expires_at"])
    now = _utc_now()

    if status == "active" and expires_dt is not None and now >= expires_dt:
        closed_ts = now.isoformat()
        cur.execute(
            "UPDATE tests SET status = 'closed', closed_at = COALESCE(closed_at, ?) WHERE code = ?",
            (closed_ts, clean_code),
        )
        conn.commit()
        row = cur.execute("SELECT * FROM tests WHERE code = ?", (clean_code,)).fetchone()

    return row


def _can_manage_test(user_id: int, test_row: sqlite3.Row) -> bool:
    creator_id = int(test_row["creator_id"] or 0)
    return user_id in TEACHER_IDS or (creator_id != 0 and user_id == creator_id)


# ==========================================
# YUMSHOQ CHEGARALANGAN RASCH MODELI
# ==========================================
def get_grade(score: float) -> str:
    if score >= 70:
        return "A+"
    if score >= 65:
        return "A"
    if score >= 60:
        return "B+"
    if score >= 55:
        return "B"
    if score >= 50:
        return "C+"
    if score >= 46:
        return "C"
    return "Daraja yo'q"


def _normalize_text_answer(val: str) -> str:
    cleaned = " ".join(str(val).strip().lower().split())
    num_candidate = cleaned.replace(",", ".")
    try:
        return str(float(num_candidate))
    except ValueError:
        return cleaned


def _is_answer_correct(index: int, user_ans: str, correct_ans: str) -> bool:
    if index < MCQ_COUNT:
        return str(user_ans).strip().upper() == str(correct_ans).strip().upper()

    norm_user = _normalize_text_answer(user_ans)
    variants = [
        _normalize_text_answer(part)
        for part in str(correct_ans).split("/")
        if str(part).strip()
    ]
    return norm_user in variants if variants else norm_user == _normalize_text_answer(correct_ans)


def compute_rasch_scores(test_code: str):
    rows = cur.execute(
        "SELECT user_id, full_name, answers_json, binary_json FROM submissions WHERE test_code = ?",
        (test_code,),
    ).fetchall()
    if not rows:
        return []

    matrix = np.array([json.loads(r["binary_json"]) for r in rows], dtype=float)
    n_students, n_items = matrix.shape

    if n_items == 0:
        return []

    if n_students < 2:
        weights = np.full(n_items, MAX_SCORE / n_items, dtype=float)
    else:
        p = np.clip(matrix.mean(axis=0), 0.05, 0.95)
        difficulty = 1.0 - p
        denom = float(difficulty.max() - difficulty.min())
        if denom < 1e-9:
            weights = np.full(n_items, MAX_SCORE / n_items, dtype=float)
        else:
            norm_diff = (difficulty - difficulty.min()) / denom
            weights = MIN_ITEM_WEIGHT + norm_diff * (MAX_ITEM_WEIGHT - MIN_ITEM_WEIGHT)
            weights = np.clip(weights, MIN_ITEM_WEIGHT, MAX_ITEM_WEIGHT)

    max_possible = float(weights.sum())
    if max_possible <= 0:
        scores = np.zeros(n_students, dtype=float)
    else:
        raw_scores = matrix @ weights
        scores = np.round((raw_scores / max_possible) * MAX_SCORE, 2)

    results = []
    for idx, r in enumerate(rows):
        correct_cnt = int(matrix[idx].sum())
        pct = round((correct_cnt / TOTAL_QUESTIONS) * 100, 1)
        sc = float(scores[idx])
        results.append({
            "user_id": r["user_id"],
            "full_name": r["full_name"],
            "user_answers": json.loads(r["answers_json"]),
            "binary": [int(x) for x in matrix[idx]],
            "correct_count": correct_cnt,
            "total": TOTAL_QUESTIONS,
            "percent": pct,
            "score": sc,
            "grade": get_grade(sc),
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def _build_student_review(test_row: sqlite3.Row, user_id: int) -> dict:
    clean_code = test_row["code"]
    sub = cur.execute(
        "SELECT full_name, answers_json, binary_json FROM submissions WHERE test_code = ? AND user_id = ?",
        (clean_code, user_id),
    ).fetchone()
    if not sub:
        raise HTTPException(status_code=404, detail="Bu test bo'yicha javobingiz topilmadi")

    correct_answers = json.loads(test_row["answers_json"])
    sources_list = json.loads(test_row["sources_json"]) if test_row["sources_json"] else [""] * TOTAL_QUESTIONS
    user_answers = json.loads(sub["answers_json"])
    binary = json.loads(sub["binary_json"])

    all_results = compute_rasch_scores(clean_code)
    me = next((item for item in all_results if item["user_id"] == user_id), None)
    if me is None:
        raise HTTPException(status_code=500, detail="Natijani hisoblashda xatolik yuz berdi")

    details = [
        {
            "q_num": i + 1,
            "user_ans": user_answers[i] if i < len(user_answers) else "",
            "correct_ans": correct_answers[i] if i < len(correct_answers) else "",
            "is_correct": bool(i < len(binary) and binary[i] == 1),
            "source": sources_list[i] if i < len(sources_list) else "",
        }
        for i in range(TOTAL_QUESTIONS)
    ]

    return {
        "code": clean_code,
        "status": test_row["status"],
        "full_name": sub["full_name"],
        "score": me["score"],
        "max_score": MAX_SCORE,
        "grade": me["grade"],
        "correct_count": me["correct_count"],
        "total": TOTAL_QUESTIONS,
        "percent": me["percent"],
        "details": details,
    }


# ==========================================
# FASTAPI (MINI ILOVA BACKEND)
# ==========================================
app = FastAPI(title="Rasch Milliy Sertifikat WebApp")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateTestPayload(BaseModel):
    user_id: int
    code: str
    answers: list[str]
    sources: list[str] = []
    duration_minutes: int = Field(default=90, ge=1, le=1440)


class CloseTestPayload(BaseModel):
    user_id: int


class SubmitTestPayload(BaseModel):
    user_id: int
    full_name: str
    code: str
    answers: list[str]


def _normalize_answers(raw_answers: list[str]) -> list[str]:
    if len(raw_answers) != TOTAL_QUESTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Javoblar soni aynan {TOTAL_QUESTIONS} ta bo'lishi kerak",
        )

    cleaned: list[str] = []
    for idx, a in enumerate(raw_answers):
        val = " ".join(str(a).strip().split())
        if not val:
            raise HTTPException(
                status_code=400,
                detail=f"{idx + 1}-savol javobi bo'sh bo'lmasligi kerak",
            )
        if idx < MCQ_COUNT:
            upper_val = val.upper()
            if upper_val not in VALID_OPTIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"{idx + 1}-savol javobi A, B, C yoki D bo'lishi kerak",
                )
            cleaned.append(upper_val)
        else:
            cleaned.append(val)
    return cleaned


@app.get("/", response_class=HTMLResponse)
async def serve_webapp():
    if not WEBAPP_PATH.exists():
        raise HTTPException(status_code=404, detail="webapp.html fayli topilmadi")
    return WEBAPP_PATH.read_text(encoding="utf-8")


@app.get("/api/role/{user_id}")
async def get_role(user_id: int):
    return {"is_teacher": user_id in TEACHER_IDS}


@app.get("/api/test/{code}")
async def get_test(code: str):
    row = _get_test_and_sync_status(code)
    expires_dt = _parse_iso(row["expires_at"])
    remaining_sec = max(0, int((expires_dt - _utc_now()).total_seconds())) if expires_dt else None
    is_open = row["status"] == "active" and (remaining_sec is None or remaining_sec > 0)
    return {
        "code": row["code"],
        "total_questions": TOTAL_QUESTIONS,
        "status": row["status"],
        "is_open": is_open,
        "expires_at": row["expires_at"],
        "remaining_seconds": remaining_sec,
    }


@app.post("/api/teacher/test")
async def create_test(payload: CreateTestPayload):
    if payload.user_id not in TEACHER_IDS:
        raise HTTPException(status_code=403, detail="Faqat o'qituvchi test yarata oladi")

    clean_code = payload.code.strip().upper()
    if not clean_code:
        raise HTTPException(status_code=400, detail="Test kodi bo'sh bo'lmasligi kerak")

    clean_ans = _normalize_answers(payload.answers)
    clean_sources = [
        (payload.sources[i].strip() if i < len(payload.sources) and payload.sources[i] else "")
        for i in range(TOTAL_QUESTIONS)
    ]

    now = _utc_now()
    expires_at = (now + timedelta(minutes=payload.duration_minutes)).isoformat()

    cur.execute(
        """
        INSERT INTO tests (code, creator_id, status, created_at, expires_at, closed_at, answers_json, sources_json)
        VALUES (?, ?, 'active', ?, ?, NULL, ?, ?)
        ON CONFLICT(code) DO UPDATE SET
            creator_id = excluded.creator_id,
            status = 'active',
            created_at = excluded.created_at,
            expires_at = excluded.expires_at,
            closed_at = NULL,
            answers_json = excluded.answers_json,
            sources_json = excluded.sources_json
        """,
        (clean_code, payload.user_id, now.isoformat(), expires_at, json.dumps(clean_ans), json.dumps(clean_sources)),
    )
    conn.commit()
    return {
        "status": "ok",
        "code": clean_code,
        "test_status": "active",
        "expires_at": expires_at,
    }


@app.post("/api/teacher/test/{code}/close")
async def close_test(code: str, payload: CloseTestPayload):
    row = _get_test_and_sync_status(code)
    if not _can_manage_test(payload.user_id, row):
        raise HTTPException(status_code=403, detail="Faqat testni yaratgan shaxs uni tugata oladi")

    now_iso = _utc_now().isoformat()
    cur.execute(
        "UPDATE tests SET status = 'closed', closed_at = COALESCE(closed_at, ?) WHERE code = ?",
        (now_iso, row["code"]),
    )
    conn.commit()
    return {"status": "ok", "code": row["code"], "test_status": "closed", "closed_at": now_iso}


@app.get("/api/teacher/results/{code}")
async def teacher_results(code: str, user_id: int):
    row = _get_test_and_sync_status(code)
    if not _can_manage_test(user_id, row):
        raise HTTPException(status_code=403, detail="Natijalarni faqat test yaratuvchisi ko'ra oladi")

    clean_code = row["code"]
    rows = compute_rasch_scores(clean_code)
    return {
        "code": clean_code,
        "status": row["status"],
        "expires_at": row["expires_at"],
        "closed_at": row["closed_at"],
        "students": [
            {
                "full_name": r["full_name"],
                "correct_count": r["correct_count"],
                "total": r["total"],
                "percent": r["percent"],
                "score": r["score"],
                "grade": r["grade"],
            }
            for r in rows
        ],
    }


@app.post("/api/student/submit")
async def submit_test(payload: SubmitTestPayload):
    row = _get_test_and_sync_status(payload.code)
    if row["status"] != "active":
        raise HTTPException(status_code=403, detail="Test yakunlangan yoki vaqti tugagan")

    clean_code = row["code"]
    correct_answers = json.loads(row["answers_json"])
    user_answers = _normalize_answers(payload.answers)

    binary = [
        1 if _is_answer_correct(i, u, c) else 0
        for i, (u, c) in enumerate(zip(user_answers, correct_answers))
    ]
    full_name = payload.full_name.strip() or "O'quvchi"

    cur.execute(
        """
        INSERT INTO submissions (test_code, user_id, full_name, answers_json, binary_json)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(test_code, user_id) DO UPDATE SET
            full_name = excluded.full_name,
            answers_json = excluded.answers_json,
            binary_json = excluded.binary_json
        """,
        (clean_code, payload.user_id, full_name, json.dumps(user_answers), json.dumps(binary)),
    )
    conn.commit()

    # Test hali faol bo'lsa, to'g'ri/noto'g'ri kalitlar yashirin turadi
    return {
        "code": clean_code,
        "status": "active",
        "pending_review": True,
        "message": "Javoblaringiz qabul qilindi. Test yakunlangach natijangiz va to'g'ri/noto'g'ri javoblar ochiladi.",
        "total": TOTAL_QUESTIONS,
    }


@app.get("/api/student/result/{code}")
async def student_result(code: str, user_id: int):
    row = _get_test_and_sync_status(code)
    if row["status"] != "closed":
        raise HTTPException(
            status_code=423,
            detail="Test hali yakunlanmagan. Javoblar test yopilgandan keyin ko'rinadi.",
        )
    return _build_student_review(row, user_id)


@app.get("/api/profile/{user_id}")
async def user_profile(user_id: int):
    subs = cur.execute(
        "SELECT DISTINCT test_code FROM submissions WHERE user_id = ? ORDER BY id DESC",
        (user_id,),
    ).fetchall()
    history = []
    for s in subs:
        code = s["test_code"]
        try:
            row = _get_test_and_sync_status(code)
        except HTTPException:
            continue
        if row["status"] != "closed":
            history.append({
                "code": code,
                "status": "active",
                "correct_count": "-",
                "total": TOTAL_QUESTIONS,
                "percent": "-",
                "score": "-",
                "max_score": MAX_SCORE,
                "grade": "Kutilmoqda",
            })
        else:
            rev = _build_student_review(row, user_id)
            history.append({
                "code": code,
                "status": "closed",
                "correct_count": rev["correct_count"],
                "total": rev["total"],
                "percent": rev["percent"],
                "score": rev["score"],
                "max_score": MAX_SCORE,
                "grade": rev["grade"],
            })
    return {"user_id": user_id, "history": history}


# ==========================================
# TELEGRAM BOT + FASTAPI SERVER
# ==========================================
async def run_bot(bot: Bot, dp: Dispatcher):
    await dp.start_polling(bot)


async def run_api():
    port = int(os.getenv("PORT", "8000"))
    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


async def main():
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()

    @dp.message(CommandStart())
    async def cmd_start(message: Message):
        user_id = message.from_user.id if message.from_user else 0
        role_text = "👨‍🏫 O'qituvchi menyusi" if user_id in TEACHER_IDS else "🎓 O'quvchi menyusi"
        kb = ReplyKeyboardMarkup(
            keyboard=[
                [KeyboardButton(text="🚀 Test ilovasini ochish", web_app=WebAppInfo(url=WEBAPP_URL))]
            ],
            resize_keyboard=True,
        )
        await message.answer(
            f"Assalomu alaykum! ({role_text})\n\n"
            "Pastdagi **«🚀 Test ilovasini ochish»** tugmasini bosing — ilova ichida test kodini kiritib, "
            "45 ta savolga javob berishingiz yoki o'qituvchi sifatida natijalar jadvalini ko'rishingiz mumkin.",
            reply_markup=kb,
        )

    try:
        await asyncio.gather(run_api(), run_bot(bot, dp))
    finally:
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())