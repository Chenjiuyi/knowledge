"""知识库检索：markdown 按标题分块 + BM25 排序，每块携带出处（文件 + 章节）。"""
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import jieba

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"


@dataclass
class Chunk:
    file: str
    section: str
    text: str
    tokens: list = field(default_factory=list)


def load_chunks(knowledge_dir: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    chunks = []
    for md in sorted(knowledge_dir.glob("*.md")):
        section, buf = "", []
        for line in md.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^(#{1,3})\s+(.*)", line)
            if m:
                if buf and any(buf):
                    chunks.append(Chunk(md.name, section, "\n".join(buf).strip()))
                section = m.group(2).strip()
                buf = [line]
            else:
                buf.append(line)
        if buf and any(buf):
            chunks.append(Chunk(md.name, section, "\n".join(buf).strip()))
    for c in chunks:
        c.tokens = list(jieba.cut_for_search(c.text))
    return chunks


class BM25:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.doc_len = [len(c.tokens) for c in chunks]
        self.avgdl = sum(self.doc_len) / max(len(chunks), 1)
        self.df: dict[str, int] = {}
        for c in chunks:
            for t in set(c.tokens):
                self.df[t] = self.df.get(t, 0) + 1
        self.k1, self.b = 1.5, 0.75

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        q_tokens = list(jieba.cut_for_search(query))
        scored = []
        n = len(self.chunks)
        for i, c in enumerate(self.chunks):
            s = 0.0
            for t in q_tokens:
                tf = c.tokens.count(t)
                if tf == 0:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                s += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl))
            if s > 0:
                scored.append((c, s, _token_hit_ratio(c.tokens, q_tokens)))
        # 同时要求 BM25 有分且命中了大部分查询词，双条件过滤拼凑命中
        qualified = [(c, s) for c, s, ratio in scored if ratio >= 0.34]
        if not qualified:
            return []
        qualified.sort(key=lambda x: x[1], reverse=True)
        return qualified[:top_k]


def normalize_score(score: float, query: str) -> float:
    """BM25 原始分数归一化到 0~1，仅用于前端展示置信度。"""
    q_tokens = [t for t in jieba.cut_for_search(query) if len(t.strip()) > 1]
    if not q_tokens:
        return 0.0
    return min(score / (len(q_tokens) * 6.0), 1.0)


def _token_hit_ratio(hit_tokens: list, q_tokens: list) -> float:
    # 停用词/单字不参与命中占比计算，否则"了、的"这类词会稀释分母
    stopwords = {"了", "的", "吗", "呢", "怎么", "怎么办", "什么", "是", "有", "在", "我", "你们", "多少", "哪些"}
    q_set = {t for t in q_tokens if t not in stopwords and len(t.strip()) > 1}
    if not q_set:
        q_set = {t for t in q_tokens if t}
    return sum(1 for t in hit_tokens if t in q_set) / len(q_set) if q_set else 0.0


def retrieve(query: str, knowledge_dir: Path = KNOWLEDGE_DIR, top_k: int = 3):
    """返回 (带分数的命中块, 是否命中)。是否命中由 BM25.search 内的词命中率门槛决定。"""
    chunks = load_chunks(knowledge_dir)
    if not chunks:
        return [], False
    bm25 = BM25(chunks)
    hits = bm25.search(query, top_k=top_k)
    return hits, bool(hits)


if __name__ == "__main__":
    hits, found = retrieve("退货退款流程是什么")
    assert found, "命中测试失败：退货问题应能检索到"
    assert any("退款" in c.text or "退货" in c.text for c, _ in hits)
    hits2, found2 = retrieve("公司食堂菜单有哪些")
    assert not found2, "未命中测试失败：无关问题不应命中"
    print("self-check ok:", [(c.file, c.section, round(s, 2)) for c, s in hits])
