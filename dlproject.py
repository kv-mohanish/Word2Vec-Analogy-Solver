import streamlit as st
from analogy import DemoVectors, solve

st.set_page_config(page_title="Word Vector Analogy Lab")
st.title("🧠 Word Vector Analogy Lab")
st.markdown("Find D in **A is to B as C is to D**, using B − A + C.")
st.caption("Cosine similarity ranks vectors; it is not a probability or proof of meaning.")
model = st.selectbox("Embedding source", ["Offline synthetic demo", "glove-wiki-gigaword-50", "word2vec-google-news-300"])
if model == "Offline synthetic demo":
    st.info("Tiny hand-built vectors for learning arithmetic; not a trained model. Vocabulary: man, woman, king, queen, apple, banana.")
else:
    st.warning("The selected pretrained model requires a one-time download and may use substantial disk space/RAM. Google News is especially large.")

@st.cache_resource(show_spinner="Loading embeddings…")
def load(model_name):
    import gensim.downloader as api
    return api.load(model_name)

with st.form("analogy"):
    a=st.text_input("A", "man")
    b=st.text_input("B", "king")
    c=st.text_input("C", "woman")
    count=st.slider("Top results",1,10,5)
    submitted=st.form_submit_button("Solve analogy")
if submitted:
    try:
        vectors=DemoVectors() if model=="Offline synthetic demo" else load(model)
        results=solve(vectors,a,b,c,count)
        if not results:
            st.warning("No candidates found.")
        else:
            st.success(f"{a} is to {b} as {c} is to {results[0][0]}")
            st.table([{"Rank":i+1,"Word":w,"Cosine similarity":round(s,4)} for i,(w,s) in enumerate(results)])
    except ValueError as exc:
        st.error(str(exc))
    except Exception:
        st.error("Could not load or query the model. Try the offline demo or check download/connectivity.")
