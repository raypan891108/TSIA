"""
使用者管理端點（admin only）

路由前綴 /api/admin/users，由 Nginx 層限制僅內網可存取。
所有端點另有 require_admin 依賴雙重保護。

GET    /api/admin/users          — 列出所有使用者
POST   /api/admin/users          — 建立使用者
PUT    /api/admin/users/{id}     — 修改角色 / 啟停帳號 / Email
DELETE /api/admin/users/{id}     — 刪除使用者
POST   /api/admin/users/{id}/reset-password — 重設密碼
POST   /api/admin/users/{id}/unlock         — 手動解鎖
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, field_validator

from api.auth import UserInfo, get_password_hash, require_admin, _get_conn

router = APIRouter(prefix='/api/admin/users', tags=['admin'])


# ── Pydantic 模型 ─────────────────────────────────────────────
class UserOut(BaseModel):
    id: int
    username: str
    email: Optional[str]
    role: str
    is_active: bool
    created_at: str
    last_login: Optional[str]
    failed_attempts: int
    locked_until: Optional[str]


class CreateUserRequest(BaseModel):
    username: str
    email: Optional[str] = None
    password: str
    role: str = 'viewer'

    @field_validator('username')
    @classmethod
    def validate_username(cls, v: str) -> str:
        if len(v) < 2:
            raise ValueError('使用者名稱至少 2 字元')
        return v.strip()

    @field_validator('password')
    @classmethod
    def validate_password(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError('密碼長度至少 8 字元')
        if not any(c.isdigit() or not c.isalpha() for c in v):
            raise ValueError('密碼須包含至少一個數字或特殊字元')
        return v

    @field_validator('role')
    @classmethod
    def validate_role(cls, v: str) -> str:
        if v not in ('admin', 'viewer'):
            raise ValueError('role 只能是 admin 或 viewer')
        return v


class UpdateUserRequest(BaseModel):
    email: Optional[str] = None
    role: Optional[str] = None
    is_active: Optional[bool] = None

    @field_validator('role')
    @classmethod
    def validate_role(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ('admin', 'viewer'):
            raise ValueError('role 只能是 admin 或 viewer')
        return v


class ResetPasswordRequest(BaseModel):
    new_password: str

    @field_validator('new_password')
    @classmethod
    def validate_password(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError('密碼長度至少 8 字元')
        if not any(c.isdigit() or not c.isalpha() for c in v):
            raise ValueError('密碼須包含至少一個數字或特殊字元')
        return v


# ── Helper ────────────────────────────────────────────────────
def _row_to_dict(row) -> dict:
    keys = ['id', 'username', 'email', 'role', 'is_active',
            'created_at', 'last_login', 'failed_attempts', 'locked_until']
    d = dict(zip(keys, row))
    d['created_at']  = d['created_at'].isoformat()  if d['created_at']  else None
    d['last_login']  = d['last_login'].isoformat()   if d['last_login']  else None
    d['locked_until'] = d['locked_until'].isoformat() if d['locked_until'] else None
    return d


# ── 端點 ──────────────────────────────────────────────────────
@router.get('', response_model=list[UserOut])
async def list_users(admin: UserInfo = Depends(require_admin)):
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                'SELECT id, username, email, role, is_active, created_at, '
                'last_login, failed_attempts, locked_until FROM users ORDER BY id'
            )
            return [_row_to_dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


@router.post('', status_code=status.HTTP_201_CREATED)
async def create_user(body: CreateUserRequest, admin: UserInfo = Depends(require_admin)):
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            try:
                cur.execute(
                    'INSERT INTO users (username, email, password_hash, role) '
                    'VALUES (%s, %s, %s, %s) RETURNING id',
                    (body.username, body.email, get_password_hash(body.password), body.role),
                )
                new_id = cur.fetchone()[0]
            except Exception as e:
                if 'unique' in str(e).lower():
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail='使用者名稱或 Email 已存在',
                    )
                raise
        conn.commit()
        return {'id': new_id, 'username': body.username, 'role': body.role}
    finally:
        conn.close()


@router.put('/{user_id}')
async def update_user(
    user_id: int,
    body: UpdateUserRequest,
    admin: UserInfo = Depends(require_admin),
):
    if user_id == admin.id and body.role == 'viewer':
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='不可降低自己的管理員權限',
        )
    if user_id == admin.id and body.is_active is False:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='不可停用自己的帳號',
        )

    fields, values = [], []
    if body.email is not None:
        fields.append('email = %s');     values.append(body.email)
    if body.role is not None:
        fields.append('role = %s');      values.append(body.role)
    if body.is_active is not None:
        fields.append('is_active = %s'); values.append(body.is_active)

    if not fields:
        raise HTTPException(status_code=400, detail='未提供任何更新欄位')

    values.append(user_id)
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f'UPDATE users SET {", ".join(fields)} WHERE id = %s RETURNING id',
                values,
            )
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail='使用者不存在')
        conn.commit()
    finally:
        conn.close()
    return {'message': '已更新'}


@router.delete('/{user_id}')
async def delete_user(user_id: int, admin: UserInfo = Depends(require_admin)):
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail='不可刪除自己的帳號')
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute('DELETE FROM users WHERE id = %s RETURNING id', (user_id,))
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail='使用者不存在')
        conn.commit()
    finally:
        conn.close()
    return {'message': '已刪除'}


@router.post('/{user_id}/reset-password')
async def reset_password(
    user_id: int,
    body: ResetPasswordRequest,
    admin: UserInfo = Depends(require_admin),
):
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                'UPDATE users SET password_hash = %s, failed_attempts = 0, locked_until = NULL '
                'WHERE id = %s RETURNING id',
                (get_password_hash(body.new_password), user_id),
            )
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail='使用者不存在')
        conn.commit()
    finally:
        conn.close()
    return {'message': '密碼已重設'}


@router.post('/{user_id}/unlock')
async def unlock_user(user_id: int, admin: UserInfo = Depends(require_admin)):
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                'UPDATE users SET failed_attempts = 0, locked_until = NULL '
                'WHERE id = %s RETURNING id',
                (user_id,),
            )
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail='使用者不存在')
        conn.commit()
    finally:
        conn.close()
    return {'message': '帳號已解鎖'}
