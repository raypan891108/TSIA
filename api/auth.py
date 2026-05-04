"""
JWT 認證模組（v2 — 多帳號）

從 users 表驗證，bcrypt 密碼，帳號鎖定保護：
  - 連續失敗 5 次 → 鎖定 15 分鐘
  - get_current_user() 回傳 UserInfo（含 role）
  - require_admin() 限制管理員角色
  - bootstrap_admin() 啟動時從 .env 建立初始管理員
"""
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

import psycopg2
from dotenv import load_dotenv
from fastapi import Cookie, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logger = logging.getLogger(__name__)

SECRET_KEY = os.getenv('JWT_SECRET_KEY')
if not SECRET_KEY:
    raise RuntimeError(
        '環境變數 JWT_SECRET_KEY 未設定。'
        '請執行 openssl rand -hex 32 產生並填入 .env'
    )
ALGORITHM       = 'HS256'
EXPIRE_MINUTES  = int(os.getenv('JWT_EXPIRE_MINUTES', 480))
MAX_FAILED      = 5    # 連續失敗上限
LOCKOUT_MINUTES = 15   # 鎖定分鐘數

pwd_context   = CryptContext(schemes=['bcrypt'], deprecated='auto')
oauth2_scheme = OAuth2PasswordBearer(tokenUrl='/api/auth/login', auto_error=False)


# ── 使用者資訊 ────────────────────────────────────────────────
@dataclass
class UserInfo:
    id: int
    username: str
    role: str
    email: Optional[str] = None


# ── 帳號鎖定例外 ──────────────────────────────────────────────
class AccountLockedException(Exception):
    def __init__(self, locked_until: datetime):
        self.locked_until = locked_until


# ── 密碼工具 ──────────────────────────────────────────────────
def get_password_hash(plain: str) -> str:
    return pwd_context.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


# ── DB 連線 ───────────────────────────────────────────────────
def _get_conn():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'localhost'),
        port=int(os.getenv('POSTGRES_PORT', 5432)),
        dbname=os.getenv('POSTGRES_DB', 'tsia'),
        user=os.getenv('POSTGRES_USER'),
        password=os.getenv('POSTGRES_PASSWORD'),
    )


# ── 登入驗證（含鎖定邏輯）────────────────────────────────────
def authenticate(username: str, password: str) -> Optional[UserInfo]:
    """
    驗證帳號密碼。
    - 帳號鎖定中 → 拋出 AccountLockedException
    - 密碼錯誤   → 更新 failed_attempts，回傳 None
    - 驗證成功   → 重置計數，更新 last_login，回傳 UserInfo
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                'SELECT id, username, password_hash, role, is_active, '
                'failed_attempts, locked_until FROM users WHERE username = %s',
                (username,),
            )
            row = cur.fetchone()

        if not row:
            return None

        uid, uname, pw_hash, role, is_active, failed, locked_until = row

        if not is_active:
            return None

        # 帳號鎖定中
        if locked_until:
            if locked_until.tzinfo is None:
                locked_until = locked_until.replace(tzinfo=timezone.utc)
            if locked_until > datetime.now(timezone.utc):
                raise AccountLockedException(locked_until)

        # 密碼錯誤
        if not verify_password(password, pw_hash):
            new_failed = failed + 1
            with conn.cursor() as cur:
                if new_failed >= MAX_FAILED:
                    lock_time = datetime.now(timezone.utc) + timedelta(minutes=LOCKOUT_MINUTES)
                    cur.execute(
                        'UPDATE users SET failed_attempts = %s, locked_until = %s WHERE id = %s',
                        (new_failed, lock_time, uid),
                    )
                else:
                    cur.execute(
                        'UPDATE users SET failed_attempts = %s WHERE id = %s',
                        (new_failed, uid),
                    )
            conn.commit()
            return None

        # 登入成功
        with conn.cursor() as cur:
            cur.execute(
                'UPDATE users SET failed_attempts = 0, locked_until = NULL, '
                'last_login = NOW() WHERE id = %s',
                (uid,),
            )
        conn.commit()
        return UserInfo(id=uid, username=uname, role=role)
    finally:
        conn.close()


# ── 依 username 查詢（用於 Token 驗證）───────────────────────
def get_user_by_username(username: str) -> Optional[UserInfo]:
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                'SELECT id, username, role, email, is_active FROM users WHERE username = %s',
                (username,),
            )
            row = cur.fetchone()
        if not row:
            return None
        uid, uname, role, email, is_active = row
        if not is_active:
            return None
        return UserInfo(id=uid, username=uname, role=role, email=email)
    finally:
        conn.close()


# ── JWT 工具 ──────────────────────────────────────────────────
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    payload = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta if expires_delta else timedelta(minutes=EXPIRE_MINUTES)
    )
    payload['exp'] = expire
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Token 無效或已過期',
            headers={'WWW-Authenticate': 'Bearer'},
        )


# ── FastAPI Dependencies ──────────────────────────────────────
def get_current_user(
    bearer: Optional[str] = Depends(oauth2_scheme),
    cookie: Optional[str] = Cookie(None, alias='access_token'),
) -> UserInfo:
    """Cookie 優先，Bearer header 作備援（Swagger UI 測試用）"""
    token = cookie or bearer
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='未登入或 Token 已過期',
            headers={'WWW-Authenticate': 'Bearer'},
        )
    payload = decode_token(token)
    username: Optional[str] = payload.get('sub')
    if not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Token 內容無效',
        )
    user = get_user_by_username(username)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='帳號不存在或已停用',
        )
    return user


def require_admin(current_user: UserInfo = Depends(get_current_user)) -> UserInfo:
    """限制管理員角色，非 admin 回傳 403。"""
    if current_user.role != 'admin':
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail='需要管理員權限',
        )
    return current_user


# ── 初始管理員 bootstrap ──────────────────────────────────────
def bootstrap_admin() -> None:
    """
    API 啟動時呼叫：若 users 表為空，從 .env 建立初始管理員帳號。
    users 表不存在（migration 尚未執行）時靜默略過。
    """
    admin_user = os.getenv('ADMIN_USERNAME', 'admin')
    admin_pass = os.getenv('ADMIN_PASSWORD', '')
    if not admin_pass:
        logger.warning('[auth] ADMIN_PASSWORD 未設定，略過 bootstrap')
        return

    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute('SELECT COUNT(*) FROM users')
            if cur.fetchone()[0] > 0:
                return
            cur.execute(
                'INSERT INTO users (username, password_hash, role) '
                'VALUES (%s, %s, %s) ON CONFLICT (username) DO NOTHING',
                (admin_user, get_password_hash(admin_pass), 'admin'),
            )
        conn.commit()
        logger.info(f'[auth] 初始管理員帳號已建立：{admin_user}')
    except Exception as e:
        logger.warning(f'[auth] bootstrap_admin 略過（{e}）')
    finally:
        conn.close()
