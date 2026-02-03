# -*- coding: utf-8 -*-
"""Qwen3-Reranker-8B WebUI 演示（不加载真实模型权重）。"""
from __future__ import annotations

import gradio as gr


def fake_load_model():
    """模拟加载模型，实际不下载权重，仅用于界面演示。"""
    return "模型状态：Qwen3-Reranker-8B 已就绪（演示模式，未加载真实权重）"


def fake_rerank(query: str, documents: str, top_k: int) -> str:
    """模拟对 query 与多个 document 进行重排序并返回可视化描述。"""
    if not (query or "").strip():
        return "请输入查询文本。"
    docs = [d.strip() for d in (documents or "").strip().split("\n") if d.strip()]
    if not docs:
        return "请至少输入一段候选文档，每行一段。"
    k = max(1, min(len(docs), int(top_k) if isinstance(top_k, (int, float)) else 5))
    lines = [
        "[演示] 已对查询与候选文档进行重排序（未加载真实模型）。",
        f"查询：{query[:80]}{'...' if len(query) > 80 else ''}",
        f"Top-{k} 重排结果示例（占位）：",
    ]
    for i, doc in enumerate(docs[:k]):
        lines.append(f"  {i+1}. {doc[:60]}{'...' if len(doc) > 60 else ''} (score: 0.{9-i}xx)")
    lines.append("\n加载真实 Qwen3-Reranker-8B 后，将在此显示实际相关性得分与排序。")
    return "\n".join(lines)


def build_ui():
    with gr.Blocks(title="Qwen3-Reranker-8B WebUI") as demo:
        gr.Markdown("## Qwen3-Reranker-8B 文本重排序 · WebUI 演示")
        gr.Markdown(
            "本界面以交互方式展示 Qwen3-Reranker-8B 文本重排序模型的典型使用流程，"
            "包括模型加载状态与「查询–候选文档」重排结果展示。"
        )

        with gr.Row():
            load_btn = gr.Button("加载模型（演示）", variant="primary")
            status_box = gr.Textbox(label="模型状态", value="尚未加载", interactive=False)
        load_btn.click(fn=fake_load_model, outputs=status_box)

        with gr.Tabs():
            with gr.Tab("文本重排序"):
                gr.Markdown("在下方输入查询与多段候选文档（每行一段），模型将对文档按与查询的相关性重排序。")
                query_in = gr.Textbox(
                    label="查询",
                    placeholder="例如：中国的首都是哪里？",
                    lines=2,
                )
                docs_in = gr.Textbox(
                    label="候选文档（每行一段）",
                    placeholder="例如：\n北京是中国的首都。\n上海是中国最大的城市。",
                    lines=8,
                )
                top_k = gr.Slider(
                    minimum=1, maximum=20, value=5, step=1, label="返回 Top-K"
                )
                out = gr.Textbox(label="重排结果说明", lines=12, interactive=False)
                run_btn = gr.Button("执行重排序（演示）")
                run_btn.click(
                    fn=fake_rerank, inputs=[query_in, docs_in, top_k], outputs=out
                )

        gr.Markdown(
            "---\n*说明：当前为轻量级演示界面，未实际下载与加载 Qwen3-Reranker-8B 模型参数。*"
        )

    return demo


def main():
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=8762, share=False)


if __name__ == "__main__":
    main()
