import streamlit as st
from transformers import pipeline

MODEL_NAME = "rifkiaputri/indobert-base-id-finetune-idk-mrc"


@st.cache_resource
def load_qa_pipeline():
    return pipeline("question-answering", model=MODEL_NAME, framework="pt")


def main():
    st.set_page_config(
        page_title="QA System Indonesia",
        page_icon="🤖",
        layout="wide",
    )

    st.title("Sistem Question Answering Bahasa Indonesia")
    st.markdown("Ekstraktif QA — IndoBERT fine-tune pada IDK-MRC")

    qa = load_qa_pipeline()

    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("Konteks")
        default_context = (
            "Pangeran Harya Dipanegara (atau biasa dikenal dengan nama Pangeran Diponegoro, "
            "lahir di Ngayogyakarta Hadiningrat, 11 November 1785 – meninggal di Makassar, "
            "Hindia Belanda, 8 Januari 1855 pada umur 69 tahun) adalah salah seorang pahlawan "
            "nasional Republik Indonesia, yang memimpin Perang Diponegoro atau Perang Jawa "
            "selama periode tahun 1825 hingga 1830 melawan pemerintah Hindia Belanda."
        )
        context = st.text_area("Masukkan paragraf konteks:", default_context, height=300)

        st.subheader("Pertanyaan")
        question = st.text_input("Masukkan pertanyaan berdasarkan konteks:")

        if st.button("Jawab", type="primary"):
            if context and question:
                with st.spinner("Mencari jawaban..."):
                    result = qa(question=question, context=context)
                    answer = result["answer"]
                    score = result["score"]

                st.subheader("Jawaban")
                if answer.strip():
                    st.success(f"**{answer}**")
                    st.metric("Confidence Score", f"{score:.2%}")
                    st.caption(
                        "Nilai confidence mendekati 1 = model yakin dengan jawaban."
                    )
                else:
                    st.info("Model tidak menemukan jawaban dalam konteks.")
            else:
                st.warning("Harap isi konteks dan pertanyaan terlebih dahulu.")

    with col2:
        st.subheader("Cara Penggunaan")
        st.markdown("""
        1. **Konteks**: Tempel paragraf artikel/kalimat yang menjadi sumber informasi.
        2. **Pertanyaan**: Tulis pertanyaan dalam Bahasa Indonesia.
        3. Klik **Jawab** untuk mendapatkan jawaban.

        **Contoh pertanyaan:**
        - "Kapan Pangeran Diponegoro lahir?"
        - "Di mana Pangeran Diponegoro meninggal?"
        - "Apa yang dipimpin Pangeran Diponegoro?"
        """)

        st.subheader("Tentang Model")
        st.markdown(f"""
        - **Model**: `{MODEL_NAME}`
        - **Arsitektur**: IndoBERT (base, uncased)
        - **Dataset**: IDK-MRC (TyDiQA + unanswerable questions)
        - **Tipe**: Extractive Question Answering
        """)

        st.subheader("Catatan")
        st.caption(
            "Model ini bersifat ekstraktif — jawaban diambil langsung dari teks konteks. "
            "Jika jawaban tidak ditemukan, model akan memberikan output kosong."
        )


if __name__ == "__main__":
    main()
