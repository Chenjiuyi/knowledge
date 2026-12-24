"""客服知识库问答服务：BM25 检索 + LLM 受限生成，未命中直接拒绝回答。"""
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from openai import OpenAI

from retriever import retrieve, normalize_score

load_dotenv()

app = FastAPI(title="客服知识库问答")

client = None
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")


def get_client() -> OpenAI:
    global client
    if client is None:
        client = OpenAI(
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.getenv("LLM_API_KEY", ""),
        )
    return client

SYSTEM_PROMPT = """你是客服团队的知识库问答助手。你必须严格遵守：
1. 只依据【知识片段】内容回答，禁止使用任何外部知识或猜测。
2. 每条结论后必须标注出处，格式为【文件名 § 章节】。
3. 片段中没有的内容，直接说明"知识库中未覆盖该问题"，不要编造。
4. 用简洁的中文口语化回答，适合直接发给客户。"""


class AskRequest(BaseModel):
    question: str


@app.post("/api/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        return JSONResponse({"answer": "请输入问题。", "sources": [], "found": False})

    hits, found = retrieve(question)
    if not found:
        return {
            "answer": "抱歉，知识库中未找到与该问题相关的内容，无法作答。建议转人工客服或补充知识库文档。",
            "sources": [],
            "found": False,
        }

    context = "\n\n".join(
        f"【片段{i}】{c.file} § {c.section}\n{c.text}" for i, (c, _) in enumerate(hits, 1)
    )
    try:
        resp = get_client().chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content_prompt(context, question)},
            ],
        )
        answer = resp.choices[0].message.content.strip()
    except Exception as e:
        return JSONResponse(
            {"answer": f"LLM 调用失败，请检查 .env 配置：{e}", "sources": [], "found": False},
            status_code=502,
        )

    return {
        "answer": answer,
        "sources": [
            {
                "file": c.file,
                "section": c.section,
                "text": c.text,
                "confidence": round(normalize_score(s, question), 2),
            }
            for c, s in hits
        ],
        "found": True,
    }


def content_prompt(context: str, question: str) -> str:
    return f"【知识片段】\n{context}\n\n【客户问题】\n{question}"


from fastapi.staticfiles import StaticFiles  # noqa: E402

app.mount("/", StaticFiles(directory="static", html=True), name="static")
