import gradio as gr

from Rag_Char import HospitalReviewBot


bot = HospitalReviewBot()


def selected_hospital(value):
    return None if not value or value == "All hospitals" else value


def render_insights(hospital):
    insights = bot.aspect_insights(selected_hospital(hospital))
    if not insights:
        return "No review insights are available for this selection."
    lines = [
        "| Aspect | Reviews | Heuristic sentiment | Example evidence IDs |",
        "|---|---:|---|---|",
    ]
    lines.extend(
        f"| {item['aspect']} | {item['count']} | {item['sentiment']} | "
        f"{', '.join(f'`{review_id}`' for review_id in item['review_ids'])} |"
        for item in insights
    )
    return "\n".join(lines)


def update_user_message(user_message, history):
    history = history or []
    if not user_message or not str(user_message).strip():
        return user_message, history
    history.append({"role": "user", "content": str(user_message).strip()})
    return "", history


def generate_bot_response(history, hospital):
    if not history or history[-1]["role"] != "user":
        return history
    query = str(history[-1]["content"])
    history.append({
        "role": "assistant",
        "content": bot.get_response(query, hospital=selected_hospital(hospital)),
    })
    return history


custom_css = """
.gradio-container {
    max-width: 1080px !important;
    margin: auto !important;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.header-subtitle { color: #94A3B8 !important; }
.footer-badge {
    text-align: center; color: #64748B; font-size: 0.85rem;
    margin-top: 24px; padding-top: 16px; border-top: 1px solid #334155;
}
"""

with gr.Blocks(
    css=custom_css,
    theme=gr.themes.Soft(primary_hue="sky", neutral_hue="slate"),
    title="Hospital Review Intelligence",
) as demo:
    gr.Markdown(
        "# 🏥 Hospital Review Intelligence\n"
        "Evidence-grounded summaries of patient feedback—not medical advice."
    )
    with gr.Accordion("How this works and what it cannot do", open=False):
        gr.Markdown(
            "Reviews are loaded from the local CSV. TF-IDF and cosine similarity retrieve "
            "matching review text; Gemini can summarize that evidence when `GOOGLE_API_KEY` "
            "is configured. Every answer includes review IDs and source text. Topic sentiment "
            "is a small keyword heuristic for demonstration, not a validated sentiment model. "
            "The app does not make clinical recommendations."
        )

    hospital_choices = ["All hospitals", *bot.hospital_names]
    with gr.Row():
        hospital_filter = gr.Dropdown(
            choices=hospital_choices,
            value="All hospitals",
            label="Hospital filter",
        )
        gr.Markdown(
            f"**{len(bot.reviews):,} reviews indexed**  \n"
            f"**AI synthesis:** {'Available' if bot.llm else 'Not configured'}"
        )

    with gr.Tab("Ask the review assistant"):
        chat_history = gr.Chatbot(
            value=[{
                "role": "assistant",
                "content": "Ask about wait times, communication, staff, facilities, or billing. "
                           "I’ll show the matching review evidence.",
            }],
            type="messages",
            show_label=False,
            height=420,
            autoscroll=True,
        )
        with gr.Row():
            user_input = gr.Textbox(
                placeholder="Ask a question about patient feedback...",
                show_label=False,
                container=False,
                scale=8,
            )
            send_btn = gr.Button("Analyze", variant="primary", scale=2)
        gr.Examples(
            examples=[
                "What do patients say about wait times?",
                "Summarize feedback about communication.",
                "What complaints mention billing?",
            ],
            inputs=user_input,
            label="Example questions",
        )
        for trigger in (send_btn.click, user_input.submit):
            trigger(
                fn=update_user_message,
                inputs=[user_input, chat_history],
                outputs=[user_input, chat_history],
                queue=False,
            ).then(
                fn=generate_bot_response,
                inputs=[chat_history, hospital_filter],
                outputs=[chat_history],
            )

    with gr.Tab("Topic overview"):
        gr.Markdown(
            "Counts and sentiment are computed with keyword rules. They are exploratory "
            "signals; inspect the cited review IDs before drawing conclusions."
        )
        insight_table = gr.Markdown(render_insights("All hospitals"))
        hospital_filter.change(
            fn=render_insights,
            inputs=[hospital_filter],
            outputs=[insight_table],
        )

    gr.Markdown(
        "---\nPortfolio project • Python · scikit-learn · LangChain · Gemini · Gradio\n\n"
        "Use only for review analysis. Do not enter identifying or sensitive patient information."
    )


if __name__ == "__main__":
    demo.launch()
