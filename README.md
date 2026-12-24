# 客服团队知识库问答工具

面试测试题第 4 题：客服团队需要一个可随时调用的知识库问答工具。

## 核心约束的实现

| 约束 | 实现方式 |
|------|---------|
| 回答必须带出处（可溯源到原文片段） | 知识库按 markdown 标题分块，每块携带 `文件名 § 章节`；LLM 被要求逐句标注出处，前端可点击展开原文片段 |
| 检索不到时明确说"不知道"，不能编造 | 双保险：① 检索层用 BM25 分数 + 查询词命中率门槛过滤，低于门槛直接返回"未找到"，**根本不调用 LLM**；② system prompt 限定只能依据给定片段回答 |

## 快速开始

```bash
# 1. 安装依赖
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置 LLM（任意 OpenAI 兼容接口：OpenAI / DeepSeek / 内网网关均可）
cp .env.example .env
# 编辑 .env 填入 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL

# 3. 启动
uvicorn app:app
# 打开 http://127.0.0.1:8000
```

## 使用自己的知识库

把 markdown 文件放进 `knowledge/` 目录即可（无需重启，每次请求重新加载）。文件按 `#`/`##`/`###` 标题分块，一个标题下的内容是一个可引用的片段。

## 检索质量自测

```bash
python retriever.py
```

内置 assert 用例：命中场景（退货流程）应检索到相关章节；无关问题（食堂菜单）不应命中。

## 项目结构

```
├── app.py            # FastAPI：/api/ask 路由 + 静态页托管
├── retriever.py      # markdown 分块 + jieba 分词 + BM25 + 命中门槛
├── static/index.html # 聊天界面，回答附可展开的出处
├── knowledge/        # 知识库（示例：售后政策、物流配送、账号与会员）
└── .env.example      # LLM 接入配置模板
```

## 设计取舍（面试可聊）

- **为什么用 BM25 而不是向量检索**：知识库规模小（客服 FAQ 场景通常几百条）、术语精确（退货/退款/换货），词法匹配召回足够；零外部依赖（无 embedding 服务、无向量库），克隆即跑；分数可解释、可调试，命中门槛是确定性的。知识库变大或出现大量口语化改写问题时，再升级 embedding + 混合检索。
- **为什么"不知道"的判定放在检索层而不是让 LLM 判断**：让 LLM 判断"没有相关内容"不可靠（幻觉风险），确定性规则兜底才能保证"不编造"的硬约束。
