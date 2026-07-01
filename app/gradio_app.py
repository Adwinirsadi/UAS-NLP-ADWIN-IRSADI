import gradio as gr
from transformers import pipeline

MODEL_NAME = "rifkiaputri/indobert-base-id-finetune-idk-mrc"
qa_pipeline = pipeline("question-answering", model=MODEL_NAME, framework="pt")


def answer_question(context, question):
    if not context.strip() or not question.strip():
        return "Harap isi konteks dan pertanyaan terlebih dahulu."

    result = qa_pipeline(question=question, context=context)
    answer = result["answer"]
    score = result["score"]

    if not answer.strip() or score < 0.01:
        return "Tidak ditemukan jawaban dalam konteks."

    return f"{answer} (confidence: {score:.2%})"


with gr.Blocks(
    title="QA System Indonesia",
    theme=gr.themes.Soft(),
) as demo:
    gr.Markdown(
        """
    # Sistem Question Answering Bahasa Indonesia
    **Extractive QA** — IndoBERT fine-tune pada IDK-MRC

    Masukkan paragraf konteks dan pertanyaan, sistem akan mengekstrak jawaban langsung dari teks.
    """
    )

    with gr.Row():
        with gr.Column(scale=3):
            context = gr.Textbox(
                label="Konteks",
                placeholder="Tempel paragraf artikel atau teks di sini...",
                lines=8,
                value=(
                    "Pangeran Harya Dipanegara (atau biasa dikenal dengan nama Pangeran Diponegoro, "
                    "lahir di Ngayogyakarta Hadiningrat, 11 November 1785 – meninggal di Makassar, "
                    "Hindia Belanda, 8 Januari 1855 pada umur 69 tahun) adalah salah seorang pahlawan "
                    "nasional Republik Indonesia, yang memimpin Perang Diponegoro atau Perang Jawa "
                    "selama periode tahun 1825 hingga 1830 melawan pemerintah Hindia Belanda."
                ),
            )
            question = gr.Textbox(
                label="Pertanyaan",
                placeholder="Tulis pertanyaan berdasarkan konteks...",
                lines=2,
            )
            submit_btn = gr.Button("Jawab", variant="primary")
            output = gr.Textbox(label="Jawaban", lines=3)

        with gr.Column(scale=2):
            gr.Markdown(
                """
            ### Cara Penggunaan
            1. **Konteks**: Tempel paragraf yang menjadi sumber informasi.
            2. **Pertanyaan**: Tulis pertanyaan dalam Bahasa Indonesia.
            3. Klik **Jawab** untuk mendapatkan jawaban.

            ### Contoh Pertanyaan
            - "Kapan Pangeran Diponegoro lahir?"
            - "Di mana Pangeran Diponegoro meninggal?"
            - "Apa yang dipimpin Pangeran Diponegoro?"

            ### Tentang Model
            - **Model**: `rifkiaputri/indobert-base-id-finetune-idk-mrc`
            - **Arsitektur**: IndoBERT (base, uncased)
            - **Dataset**: IDK-MRC
            - **Tipe**: Extractive Question Answering

            ### Catatan
            Model bersifat ekstraktif — jawaban diambil langsung dari teks konteks.
            """
            )

    submit_btn.click(
        fn=answer_question,
        inputs=[context, question],
        outputs=output,
    )

    gr.Markdown("---\n*UAS Natural Language Processing — Question Answering System*")


if __name__ == "__main__":
    demo.launch()
