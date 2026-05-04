"""
認證端點

POST /api/auth/login           — 帳號密碼登入（HttpOnly Cookie）
GET  /api/auth/me              — 查詢當前登入使用者（含 role）
POST /api/auth/logout          — 登出，清除 Cookie
PUT  /api/auth/change-password — 修改自己的密碼
"""
import os
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, field_validator

from api.auth import (
    AccountLockedException,
    EXPIRE_MINUTES,
    UserInfo,
    authenticate,
    create_access_token,
    get_current_user,
    get_password_hash,
    get_user_by_username,
    verify_password,
    _get_conn,
)

_COOKIE_SECURE = os.getenv('COOKIE_SECURE', 'false').lower() == 'true'

router = APIRouter(prefix='/api/auth', tags=['auth'])


class LoginResponse(BaseModel):
    username: str
    role: str
    expires_in: int


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str

    @field_validator('new_password')
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError('密碼長度至少 8 字元')
        if not any(c.isdigit() or not c.isalpha() for c in v):
            raise ValueError('密碼須包含至少一個數字或特殊字元')
        return v


@router.post('/login', response_model=LoginResponse)
async def login(response: Response, form: OAuth2PasswordRequestForm = Depends()):
    """
    帳號密碼登入，Token 以 HttpOnly Cookie 回傳。
    連續失敗 5 次鎖定 15 分鐘。
    """
    try:
        user = authenticate(form.username, form.password)
    except AccountLockedException as e:
        remaining = max(1, int((e.locked_until - datetime.now(timezone.utc)).total_seconds() // 60))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f'帳號已鎖定，請 {remaining} 分鐘後再試',
        )

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='帳號或密碼錯誤',
            headers={'WWW-Authenticate': 'Bearer'},
        )

    token = create_access_token({'sub': user.username})
    response.set_cookie(
        key='access_token',
        value=token,
        httponly=True,
        secure=_COOKIE_SECURE,
        samesite='lax',
        max_age=EXPIRE_MINUTES * 60,
        path='/',
    )
    return LoginResponse(
        username=user.username,
        role=user.role,
        expires_in=EXPIRE_MINUTES * 60,
    )


@router.get('/me')
async def me(current_user: UserInfo = Depends(get_current_user)):
    """查詢當前登入使用者（需攜帶有效 Token）"""
    return {
        'id':       current_user.id,
        'username': current_user.username,
        'role':     current_user.role,
        'email':    current_user.email,
    }


@router.post('/logout')
async def logout(response: Response, current_user: UserInfo = Depends(get_current_user)):
    """登出，清除 HttpOnly Cookie"""
    response.delete_cookie(key='access_token', path='/')
    return {'message': f'{current_user.username} 已登出'}


@router.put('/change-password')
async def change_password(
    body: ChangePasswordRequest,
    current_user: UserInfo = Depends(get_current_user),
):
    """修改自己的密碼（需先提供現有密碼）"""
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute('SELECT password_hash FROM users WHERE id = %s', (current_user.id,))
            row = cur.fetchone()
        if not row or not verify_password(body.current_password, row[0]):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail='現有密碼不正確',
            )
        with conn.cursor() as cur:
            cur.execute(
                'UPDATE users SET password_hash = %s WHERE id = %s',
                (get_password_hash(body.new_password), current_user.id),
            )
        conn.commit()
    finally:
        conn.close()
    return {'message': '密碼已更新'}
