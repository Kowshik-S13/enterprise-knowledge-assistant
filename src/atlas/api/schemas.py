"""Request/response models for the public HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from atlas.approval import DecisionIn


class CreateThreadRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class ThreadCreated(BaseModel):
    thread_id: str


class ThreadSummary(BaseModel):
    thread_id: str
    title: str
    created_at: str


class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=32_000)
    images: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Optional images: base64 or data: URLs (PNG, JPEG, WebP or GIF; 4 MB each)",
    )
    stream: bool = Field(default=False, description="Stream Server-Sent Events instead of JSON")


class ApprovalRequest(BaseModel):
    decisions: list[DecisionIn] = Field(min_length=1)
    stream: bool = False


class ToolCallOut(BaseModel):
    id: str
    name: str
    args: dict[str, Any]
    status: str | None = None
    output_preview: str | None = None


class RunResponse(BaseModel):
    thread_id: str
    status: Literal["completed", "awaiting_approval"]
    reply: str | None
    reasoning: str | None
    tool_calls: list[ToolCallOut]
    pending_approvals: list[dict[str, Any]]
    usage: dict[str, int]


class ThreadDetail(BaseModel):
    thread_id: str
    title: str
    owner: str
    created_at: str
    messages: list[dict[str, Any]]
    pending_approvals: list[dict[str, Any]]
    audit_log: list[dict[str, Any]]
    compactions: int


class Memory(BaseModel):
    id: str
    content: str
    category: str | None = None
    created_at: str | None = None


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
