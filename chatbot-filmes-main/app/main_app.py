# main_app.py

import os
os.environ["OPENAI_API_KEY"] = "testeeee"

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import numpy as np
import json
import time
import pickle

# Import dos módulos do seu projeto CineBot
import core.database_manager as db
import core.data_processing as dp
import core.model_trainer as mt
import core.classification_model as cm

# Tenta importar a OpenAI (opcional)
try:
    import openai
except Exception:
    openai = None


# --- CONFIGURAÇÃO E CONSTANTES ---
CSV_MOVIES_PATH = 'data/tmdb_5000_movies.csv'
CSV_CREDITS_PATH = 'data/tmdb_5000_credits.csv'
st.set_page_config(page_title="CineBot — Pipeline + Chat RAG", layout="wide")

GENRE_TRANSLATIONS = {
    "ação": "Action", "aventura": "Adventure", "animação": "Animation", "comédia": "Comedy",
    "crime": "Crime", "documentário": "Documentary", "drama": "Drama", "família": "Family",
    "fantasia": "Fantasy", "história": "History", "terror": "Horror", "música": "Music",
    "mistério": "Mystery", "romance": "Romance", "ficção científica": "Science Fiction",
    "cinema tv": "TV Movie", "suspense": "Thriller", "guerra": "War", "faroeste": "Western"
}

GREETINGS = ["olá", "ola", "oi", "bom dia", "boa tarde", "boa noite", "e aí", "eae"]

# --- SESSION STATE DEFAULTS ---
if "model_trained" not in st.session_state:
    st.session_state.model_trained = False
if "predictions_made" not in st.session_state:
    st.session_state.predictions_made = False
if "prediction_df" not in st.session_state:
    st.session_state.prediction_df = None
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [{"role": "assistant", "content": "Olá! Como posso ajudar você hoje?"}]
if "rag_messages" not in st.session_state:
    st.session_state.rag_messages = []
if "metrics_classification" not in st.session_state:
    st.session_state.metrics_classification = None
if "conf_matrix" not in st.session_state:
    st.session_state.conf_matrix = None
if "rec_model_ready" not in st.session_state:
    st.session_state.rec_model_ready = False

# --- Helpers ---
@st.cache_data
def convert_df_to_csv(df):
    return df.to_csv(index=False).encode('utf-8')

from openai import OpenAI

def get_openai_client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    try:
        client = OpenAI(api_key=key)
        return client
    except Exception:
        return None



def build_rag_context(df: pd.DataFrame, max_chars: int = 4000) -> str:
    """
    Gera um contexto textual (RAG) com:
    - shape
    - resumo numérico (describe + median)
    - resumo categórico (top value_counts)
    - pequena amostra (first 5 rows)
    Retorna string limitada a max_chars.
    """
    parts = [f"Shape: {df.shape[0]} x {df.shape[1]}"]
    # num cols
    num_cols = df.select_dtypes(include='number').columns.tolist()
    if num_cols:
        desc = df[num_cols].describe().T
        desc['median'] = df[num_cols].median()
        cols = ['count', 'mean', 'median', 'std', 'min', 'max']
        parts.append("[Resumo Numérico]\n" + desc[cols].to_string())

    # cat cols
    cat_cols = df.select_dtypes(include=['object','category','bool']).columns.tolist()
    if cat_cols:
        cat_summary = []
        for c in cat_cols:
            try:
                vc = df[c].value_counts(dropna=False).head(5)
                cat_summary.append(f"{c}:\n{vc.to_string()}")
            except Exception:
                continue
        if cat_summary:
            parts.append("[Resumo Categórico]\n" + "\n".join(cat_summary))

    # sample
    try:
        sample = df.head(5).astype(str)
        parts.append("[Amostra]\n" + sample.to_csv(index=False))
    except Exception:
        pass

    ctx = "\n\n".join(parts)
    return ctx[:max_chars] + ("\n... (contexto truncado)" if len(ctx) > max_chars else "")

# --- Funções do CineBot (mantidas/adaptadas) ---
def get_best_genre():
    df = db.query_db("SELECT genre_name, average_rating FROM spec_genre_ratings ORDER BY average_rating DESC LIMIT 1")
    if df is not None and not df.empty:
        genre_en = df.iloc[0]['genre_name']
        rating = df.iloc[0]['average_rating']
        genre_pt = next((pt for pt, en in GENRE_TRANSLATIONS.items() if en == genre_en), genre_en)
        return f"O gênero com a melhor avaliação média é **{genre_pt.capitalize()}**, com nota **{rating:.2f}**!"
    return "Não consegui encontrar o melhor gênero."

def get_actors_by_movie(movie_title):
    query = 'SELECT "cast" FROM sor_credits WHERE LOWER(title) LIKE ?'
    df = db.query_db(query, params=(f'%{movie_title.lower()}%',))
    if df is not None and not df.empty:
        try:
            cast_list = json.loads(df.iloc[0]['cast'])
            top_actors = [actor['name'] for actor in cast_list[:5] if 'name' in actor]
            if top_actors:
                response = f"O elenco principal de **{movie_title}** inclui:\n"
                for actor in top_actors:
                    response += f"- {actor}\n"
                return response
            else:
                return f"Não encontrei informações de elenco para '{movie_title}'."
        except (json.JSONDecodeError, TypeError):
            return "Houve um erro ao processar as informações de elenco."
    return f"Não encontrei o filme '{movie_title}'."

def get_top_movies_by_genre(genre_name_en):
    query = """
            SELECT m.title, m.vote_average
            FROM sot_movies_clean m JOIN sot_movie_genres g ON m.movie_id = g.movie_id
            WHERE g.genre_name = ? ORDER BY m.vote_average DESC LIMIT 5;
            """
    df = db.query_db(query, params=(genre_name_en,))
    genre_pt = next((pt for pt, en in GENRE_TRANSLATIONS.items() if en == genre_name_en), genre_name_en)
    if df is not None and not df.empty:
        response = f"Aqui estão os 5 filmes de **{genre_pt.capitalize()}** mais bem avaliados:\n"
        for _, row in df.iterrows():
            response += f"- {row['title']} (Nota: {row['vote_average']:.1f})\n"
        return response
    return f"Não encontrei filmes para o gênero '{genre_pt}'."

def get_recommendations(title, cosine_sim=None, df_rec=None, with_scores=False):
    if cosine_sim is None or df_rec is None:
        return "Desculpe, o modelo de recomendação não está disponível no momento."
    try:
        idx_list = df_rec.index[df_rec['title'].str.lower() == title.lower()].tolist()
        if not idx_list:
            raise IndexError
        idx = idx_list[0]
        sim_scores = sorted(list(enumerate(cosine_sim[idx])), key=lambda x: x[1], reverse=True)[1:6]
        if with_scores:
            response = f"Analisando a similaridade para **{title}**:\n"
            for score_tuple in sim_scores:
                response += f"- **{df_rec['title'].iloc[score_tuple[0]]}** (Score: {score_tuple[1]:.2f})\n"
        else:
            response = f"Se você gostou de **{title}**, talvez também goste de:\n"
            for movie_idx in [i[0] for i in sim_scores]:
                response += f"- {df_rec['title'].iloc[movie_idx]}\n"
        return response
    except IndexError:
        return f"Não encontrei o filme '{title}' na minha base de dados."

# --- Layout / Sidebar (Uploads e Ações) ---
with st.sidebar:
    st.header("📂 Upload dos Dados (opcional)")
    uploaded_files = st.file_uploader(
        "Envie arquivos CSV (movies, credits) se quiser substituir fontes",
        type=["csv"],
        accept_multiple_files=True
    )

    st.header("⚙️ Ações")
    if st.button("🔧 Preparar DB a partir dos CSVs (setup)"):
        # executa os scripts / populates (igual ao seu setup original)
        st.info("Executando setup: criando tabelas e importando CSVs...")
        try:
            db.execute_sql_from_file('core/data/sor_movies.sql')
            # se houver upload de movies.csv, usa-o; senão usa caminho padrão
            uploaded_movies = next((f for f in uploaded_files if 'movie' in f.name.lower()), None)
            if uploaded_movies:
                df_movies = pd.read_csv(uploaded_movies)
                db.insert_csv_to_db_from_df = getattr(db, 'insert_csv_to_db_from_df', None)
                # fallback para método existente insert_csv_to_db se upload não suportado
                if callable(db.insert_csv_to_db_from_df):
                    db.insert_csv_to_db_from_df(df_movies, 'sor_movies')
                else:
                    # salva temporariamente e usa insert_csv_to_db normal
                    tmp_path = "tmp_uploaded_movies.csv"
                    df_movies.to_csv(tmp_path, index=False)
                    db.insert_csv_to_db(tmp_path, 'sor_movies', ['id','title','genres','vote_average','vote_count'])
                    os.remove(tmp_path)
            else:
                db.insert_csv_to_db(CSV_MOVIES_PATH, 'sor_movies', ['id','title','genres','vote_average','vote_count'])

            db.execute_sql_from_file('core/data/sor_credits.sql')
            uploaded_credits = next((f for f in uploaded_files if 'credit' in f.name.lower() or 'credits' in f.name.lower()), None)
            if uploaded_credits:
                df_credits = pd.read_csv(uploaded_credits)
                tmp_path = "tmp_uploaded_credits.csv"
                df_credits.to_csv(tmp_path, index=False)
                db.insert_csv_to_db(tmp_path, 'sor_credits', ['movie_id','title','cast','crew'])
                os.remove(tmp_path)
            else:
                db.insert_csv_to_db(CSV_CREDITS_PATH, 'sor_credits', ['movie_id','title','cast','crew'])

            db.execute_sql_from_file('core/data/sot_tables.sql')
            dp.process_and_normalize_data()
            db.execute_sql_from_file('core/data/spec_genre_ratings.sql')

            st.success("Setup concluído! Dados e tabelas criadas.")
        except Exception as e:
            st.error(f"Erro no setup: {e}")

    st.markdown("---")
    st.subheader("Modelo de Classificação")
    if st.button("Treinar Modelo de Classificação (sucesso de filme)"):
        with st.spinner("Treinando classificação..."):
            try:
                conf_matrix, acc_score = cm.train_classification_model()
                st.session_state.conf_matrix = conf_matrix
                st.session_state.metrics_classification = {"accuracy": acc_score}
                st.session_state.model_trained = True
            except Exception as e:
                st.error(f"Erro ao treinar modelo de classificação: {e}")
        st.success("Modelo de classificação treinado.")

    st.markdown("---")
    st.subheader("Modelo de Recomendação")
    if st.button("Treinar/Re-treinar Recomendação (embeddings/similarity)"):
        with st.spinner("Treinando modelo de recomendação..."):
            try:
                mt.train_and_save_model()
                st.session_state.rec_model_ready = True
            except Exception as e:
                st.error(f"Erro ao treinar modelo de recomendação: {e}")
        st.success("Modelo de recomendação treinado.")

    st.markdown("---")
    if st.button("🧹 Limpar sessão"):
        # opcionalmente limpa arquivos de modelo locais e sessão
        st.session_state.clear()
        st.experimental_rerun()

# --- Tabs semelhantes ao app de Empréstimo ---
tab_train, tab_predict, tab_chat, tab_rag = st.tabs(
    ["📊 Resultados do Treino", "🚀 Previsões / Execuções", "💬 Chat CineBot", "🤖 Chat RAG"]
)

# --- Aba Resultados do Treino ---
with tab_train:
    st.header("📈 Resultados e Avaliações")
    # Matriz de confusão (classificação)
    if st.session_state.conf_matrix is not None:
        st.subheader("Matriz de Confusão (Classificação)")
        fig, ax = None, None
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            fig, ax = plt.subplots()
            sns.heatmap(st.session_state.conf_matrix, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=['Previsto Não-Sucesso', 'Previsto Sucesso'],
                        yticklabels=['Real Não-Sucesso', 'Real Sucesso'])
            ax.set_ylabel('Verdadeiro'); ax.set_xlabel('Previsto')
            st.pyplot(fig)
        except Exception:
            st.text("Não foi possível exibir a matriz (dependência matplotlib/seaborn faltando).")
    else:
        st.info("Treine o modelo de classificação para ver métricas aqui.")

    # Métricas de classificação:
    if st.session_state.metrics_classification is not None:
        st.subheader("Métricas (Classificação)")
        st.json(st.session_state.metrics_classification)

    st.markdown("---")
    st.subheader("Informações do Dataset (resumo rápido)")
    # tenta carregar alguns dados do banco para mostrar resumo
    try:
        df_display = db.query_db("SELECT movie_id, title, vote_average, vote_count FROM sot_movies_clean LIMIT 10;")
        if df_display is not None and not df_display.empty:
            st.dataframe(df_display)
    except Exception:
        st.info("Dados de filmes não disponíveis para pré-visualização.")

# --- Aba Previsão (aqui pode servir para salvar/visualizar resultados de pipelines) ---
with tab_predict:
    st.header("🚀 Previsões / Exportação de Resultados")
    st.info("Nesta aplicação de filmes, essa aba pode ser usada para visualizar exports (ex.: tabelas processadas).")
    # Exemplo: exibir tabela spec_genre_ratings se existir
    df_final = None
    try:
        df_final = db.query_db("SELECT * FROM spec_genre_ratings;")
    except Exception:
        df_final = None
    if df_final is not None and not df_final.empty:
        st.subheader("Tabela final: Médias por Gênero")
        st.dataframe(df_final)
        csv_data = convert_df_to_csv(df_final)
        st.download_button("💾 Baixar tabela de gêneros", csv_data, "spec_genre_ratings.csv", "text/csv")
    else:
        st.info("Tabela final (spec_genre_ratings) não encontrada. Execute o setup para gerar.")

# --- Aba Chat CineBot (lógica de chat principal adaptada do seu CineBot) ---
with tab_chat:
    st.header("💬 Chat do CineBot")
    st.caption("Pergunte sobre filmes, recomendações, atores, top por gênero ou retreine modelos.")

    # Carrega dados de recomendação caso modelo pronto
    cosine_sim, df_rec = None, None
    try:
        cosine_sim, df_rec = mt.load_recommendation_data()
    except Exception:
        cosine_sim, df_rec = None, None

    # Inicia histórico de chat
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [{"role": "assistant", "content": "Olá! Como posso ajudar você hoje?"}]

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Sua mensagem"):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            prompt_lower = prompt.lower().strip()

            # Respostas já existentes / comandos
            if prompt_lower in GREETINGS:
                full_response = "Olá! Tudo bem? Estou à disposição para falar sobre filmes."

            elif "melhor gênero" in prompt_lower or "maior avaliação" in prompt_lower:
                full_response = get_best_genre()

            elif "atores de" in prompt_lower or "elenco de" in prompt_lower or "quem atua em" in prompt_lower:
                parts = prompt_lower.split(" de ") if " de " in prompt_lower else prompt_lower.split(" em ")
                if len(parts) > 1:
                    movie_title = " ".join(parts[1:]).strip().replace('"', '')
                    full_response = get_actors_by_movie(movie_title)
                else:
                    full_response = "Por favor, me diga de qual filme você quer saber o elenco."

            elif "filmes de" in prompt_lower or "top 5" in prompt_lower:
                parts = prompt_lower.split("filmes de") if "filmes de" in prompt_lower else prompt_lower.split("top 5")
                if len(parts) > 1:
                    genre_pt = parts[1].strip()
                    genre_en = GENRE_TRANSLATIONS.get(genre_pt)
                    if genre_en:
                        full_response = get_top_movies_by_genre(genre_en)
                    else:
                        full_response = f"Não reconheço o gênero '{genre_pt}'."
                else:
                    full_response = "Por favor, especifique um gênero."

            elif "recomende" in prompt_lower or "parecido com" in prompt_lower:
                parts = prompt.split("parecido com") if "parecido com" in prompt_lower else prompt.split("recomende")
                if len(parts) > 1:
                    movie_title = parts[1].strip().replace('"', '')
                    found_title = None
                    if df_rec is not None:
                        found_title = next((t for t in df_rec['title'] if movie_title.lower() in t.lower()), None)
                    if found_title:
                        full_response = get_recommendations(found_title, cosine_sim=cosine_sim, df_rec=df_rec)
                    else:
                        full_response = f"Não encontrei o filme '{movie_title}'."
                else:
                    full_response = "Por favor, diga um filme para eu recomendar similares."

            elif "avaliar" in prompt_lower or "similaridade" in prompt_lower:
                parts = prompt.split("avaliar") if "avaliar" in prompt_lower else prompt.split("similaridade de")
                if len(parts) > 1:
                    movie_title = parts[1].strip().replace('"', '')
                    found_title = None
                    if df_rec is not None:
                        found_title = next((t for t in df_rec['title'] if movie_title.lower() in t.lower()), None)
                    if found_title:
                        full_response = get_recommendations(found_title, cosine_sim=cosine_sim, df_rec=df_rec, with_scores=True)
                    else:
                        full_response = f"Não encontrei o filme '{movie_title}' para avaliar."
                else:
                    full_response = "Por favor, diga um filme para eu avaliar a similaridade."

            elif "treinar o modelo" in prompt_lower or "retreinar" in prompt_lower:
                with st.spinner("Retreinando o modelo de recomendação..."):
                    try:
                        mt.train_and_save_model()
                        full_response = "Pronto! O modelo de recomendação foi treinado novamente."
                    except Exception as e:
                        full_response = f"Erro ao treinar: {e}"

            elif "resumo estatístico" in prompt_lower or "estatística" in prompt_lower:
                # pega dados do banco para gerar resumo
                df = db.query_db("SELECT * FROM sot_movies_clean LIMIT 1000;")
                if df is None or df.empty:
                    full_response = "Não há dados disponíveis para gerar o resumo estatístico."
                else:
                    full_response = build_rag_context(df, max_chars=2000)

            elif "amostra" in prompt_lower or "mostrar base" in prompt_lower or "exemplo de dados" in prompt_lower:
                df = db.query_db("SELECT title, vote_average, vote_count FROM sot_movies_clean LIMIT 5;")
                if df is None or df.empty:
                    full_response = "Não foi possível obter uma amostra da base."
                else:
                    sample_text = "📋 **Amostra de filmes da base:**\n"
                    for _, row in df.iterrows():
                        sample_text += f"- {row['title']} (Nota: {row['vote_average']}, Votos: {row['vote_count']})\n"
                    full_response = sample_text

            elif "quantidade de palavras" in prompt_lower or "count de palavras" in prompt_lower:
                df = db.query_db("SELECT title FROM sot_movies_clean;")
                if df is None or df.empty:
                    full_response = "Não há dados para contar palavras."
                else:
                    all_titles = " ".join(df['title'].astype(str).tolist())
                    word_count = len(all_titles.split())
                    full_response = f"🧮 A base contém aproximadamente **{word_count} palavras** considerando os títulos dos filmes."

            else:
                full_response = ("Desculpe, não entendi. Você pode perguntar sobre 'melhor gênero', "
                                 "'atores de...', 'top 5 filmes de...', 'recomende...', "
                                 "'avaliar...', 'resumo estatístico' ou 'treinar o modelo'.")

            message_placeholder.markdown(full_response)
        st.session_state.chat_messages.append({"role": "assistant", "content": full_response})

# --- Aba Chat RAG (modo idêntico ao app emprestimo mas adaptado para filmes) ---
with tab_rag:
    st.header("🤖 Chat RAG — Perguntas com Contexto da Base de Filmes")
    st.caption("Este chat usa um contexto (resumo estatístico / amostra) gerado a partir do dataset para responder perguntas.")

    # Opção: usar CSV enviado (upload) preferencialmente, senão tenta carregar do banco
    df_rag = None
    uploaded_movies = next((f for f in uploaded_files if 'movie' in f.name.lower()), None) if 'uploaded_files' in locals() else None
    if uploaded_movies:
        try:
            df_rag = pd.read_csv(uploaded_movies)
        except Exception:
            df_rag = None

    if df_rag is None:
        # tenta carregar do banco
        try:
            df_rag = db.query_db("SELECT * FROM sot_movies_clean;")
        except Exception:
            df_rag = None

    if df_rag is None or df_rag.empty:
        st.info("Faça upload de um CSV de filmes ou execute o setup para ter dados disponíveis.")
    else:
        max_ctx_chars = st.slider("Limite do contexto (caracteres)", 500, 12000, 4000, step=500)
        show_rag_ctx = st.checkbox("Mostrar contexto RAG", value=False)
        rag_context = build_rag_context(df_rag, max_chars=max_ctx_chars)

        if show_rag_ctx:
            with st.expander("📊 Contexto RAG (resumo gerado)"):
                st.text(rag_context)

        if "rag_messages" not in st.session_state or not st.session_state.rag_messages:
            st.session_state.rag_messages = [{"role": "assistant", "content": "Olá! Use este chat para fazer perguntas sobre os dados de filmes (base + estatísticas)."}]

        for msg in st.session_state.rag_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        rag_prompt = st.chat_input("Pergunte algo sobre o conjunto de filmes (ex.: 'Qual o gênero mais bem avaliado?')")

        if rag_prompt:
            st.session_state.rag_messages.append({"role": "user", "content": rag_prompt})

            # Monta mensagens para OpenAI (se disponível)
            messages = [
                {"role": "system", "content": "Você é um assistente especializado em dados de filmes. Use o contexto para responder com precisão."},
                {"role": "user", "content": f"Contexto:\n{rag_context}"}
            ]
            # inclui histórico (apenas role user/assistant)
            for m in st.session_state.rag_messages:
                if m["role"] in ("user","assistant"):
                    messages.append(m)

            client = get_openai_client()
            if client:
                # Garante que nenhum conteúdo seja nulo
                safe_context = rag_context if rag_context else "Sem contexto disponível."
                safe_question = rag_prompt if rag_prompt else "Sem pergunta fornecida."

                try:
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {"role": "system", "content": "Você é um assistente especialista em filmes."},
                            {"role": "user", "content": f"Contexto:\n{safe_context}"},
                            {"role": "user", "content": safe_question}
                        ],
                        temperature=0.3
                    )   
                    
                    reply = response.choices[0].message.content
                except Exception as e:
                    reply = f"⚠️ Erro ao acessar OpenAI: {e}"
            else:
                # fallback local — responde com contexto limitado
                reply = f"(Sem OpenAI configurado)\nPergunta: {rag_prompt}\n\nContexto resumo:\n{rag_context[:1500]}..."

            st.session_state.rag_messages.append({"role": "assistant", "content": reply})
            with st.chat_message("assistant"):
                st.markdown(reply)
            st.rerun()
