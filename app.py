import streamlit as st
import joblib
import pandas as pd
from prepocessing import preprocess_pipeline

# Sidebar navigation
st.sidebar.title("Navigasi")
page = st.sidebar.radio("Pilih Halaman:", [
    "Mood Journal Analyzer",
    "Self-Help & Self-Check Anonim",
    "Peer Support Forum",
    "Educational Resources",
    "Panic Support Access"
])

if page == "Mood Journal Analyzer":
    st.title("RuangJiwa: Mood Journal Analyzer")
    st.markdown("Selamat datang di ruang aman Anda. Tuliskan perasaan atau pengalaman Anda di bawah ini, dan sistem akan membantu Anda memahami emosi yang dominan.")

    @st.cache_resource
    def load_model():
        try:
            pipeline = joblib.load('svm_sentiment_model.pkl')
            return pipeline
        except FileNotFoundError:
            st.error("Model 'svm_sentiment_model.pkl' tidak ditemukan. Mohon jalankan 'python model.py' terlebih dahulu untuk melatih model.")
            return None

    model = load_model()

    if model:
        user_input = st.text_area("Tuliskan perasaan Anda di sini...", height=200)

        if st.button("Analisis Emosi"):
            if user_input.strip() == "":
                st.warning("Mohon isi jurnal Anda terlebih dahulu.")
            else:
                preprocessed_input = preprocess_pipeline(user_input)
                try:
                    sentiment_label = model.predict([preprocessed_input])[0]
                    st.subheader("Hasil Analisis")
                    if sentiment_label == 'positif':
                        st.success("Sentimen: Positif")
                        st.markdown("Tetap semangat! Penting untuk mengenali dan merayakan momen-momen positif dalam hidup Anda.")
                    elif sentiment_label == 'negatif':
                        st.error("Sentimen: Negatif")
                        st.markdown("Saya di sini untuk Anda. Penting untuk tidak memendam emosi ini. Jika perasaan ini terus berlanjut, pertimbangkan untuk mencari dukungan lebih lanjut.")
                        st.markdown("---")
                        st.info("Jika Anda merasa terbebani, Anda dapat melakukan skrining mandiri atau mencari dukungan di fitur **Self-Help & Self-Check Anonim**.")
                        # PANIC SUPPORT TRIGGER: highlight Panic Support Access
                        st.warning("\n\n🚨 Kami mendeteksi emosi negatif intens. Jika Anda membutuhkan bantuan segera, silakan akses fitur **Panic Support Access** di menu samping! 🚨")
                    else:
                        st.info("Sentimen: Netral")
                        st.markdown("Emosi Anda tampak netral saat ini. Terkadang, tidak ada perasaan yang kuat juga merupakan bagian dari proses. Anda dapat mencoba menulis lebih detail untuk memahami emosi Anda.")
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat memprediksi: {e}")
elif page == "Panic Support Access":
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:80vh;">
        <h2 style="color:#444;text-align:center;margin-bottom:0.2em;">Tenang, Ada kita disini</h2>
        <div style="color:#888;text-align:center;margin-bottom:2em;">Hubungi kita, kapanpun kamu butuh yaa</div>
        <div style="display:flex;align-items:center;justify-content:center;">
            <img src="https://img.icons8.com/fluency/160/phone.png" alt="Panic Support" style="width:160px;height:160px;background:#ff5a5a;border-radius:50%;padding:24px;box-shadow:0 2px 12px #ffbaba;"/>
        </div>
        <div style="margin-top:2em;text-align:center;">
            <a href="tel:021-12345678" style="background:#ff5a5a;color:#fff;padding:12px 32px;border-radius:8px;text-decoration:none;font-weight:600;font-size:1.1em;">Hubungi Sekarang</a>
        </div>
    </div>
    """, unsafe_allow_html=True)

elif page == "Self-Help & Self-Check Anonim":
    st.title("Self-Check")
    st.markdown("""
    Lakukan penilaian mandiri untuk memahami kondisi psikologis Anda menggunakan alat terstandar secara anonim.
    """)

    st.markdown("""
        <style>
        .selfcheck-card {
            background: #f8f6ff;
            border-radius: 18px;
            padding: 18px 18px 18px 18px;
            margin-bottom: 18px;
            box-shadow: 0 2px 8px rgba(120, 120, 180, 0.08);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .selfcheck-btn {
            background: #a68cf1;
            color: #fff;
            border: none;
            border-radius: 8px;
            padding: 8px 32px;
            font-size: 1.1em;
            font-weight: 600;
            cursor: pointer;
        }
        </style>
    """, unsafe_allow_html=True)

    # State for which form is open
    if 'selfcheck_form' not in st.session_state:
        st.session_state['selfcheck_form'] = None

    def reset_selfcheck():
        st.session_state['selfcheck_form'] = None

    # GHQ-12 (English, Likert 0-3, as per user)
    ghq_questions = [
        "Apakah Anda merasa mampu berkonsentrasi??",
        "Apakah Anda kehilangan banyak tidur karena khawatir??",
        "Apakah Anda merasa peran sehari-hari Anda penuh dengan tekanan?",
        "Apakah Anda merasa mampu menghadapi masalah Anda?",
        "Apakah Anda merasa mampu mengambil keputusan?",
        "Apakah Anda merasa selalu tegang atau tertekan?",
        "Apakah Anda tidak bisa menikmati aktivitas sehari-hari?",
        "Apakah Anda merasa tidak bahagia dan tertekan?",
        "Apakah Anda kehilangan kepercayaan diri?",
        "Apakah Anda merasa diri Anda tidak berguna?",
        "Apakah Anda merasa kurang bahagia dibanding biasanya?",
        "Apakah Anda merasa tidak mampu mengatasi kesulitan?"
    ]
    ghq_options = [
        "Lebih dari biasanya",
        "Sama seperti biasanya",
        "Kurang dari biasanya",
        "Jauh lebih sedikit dari biasanya"
    ]
    ghq_scores = [0, 1, 2, 3]

    # DASS-21
    dass_questions = [
        "Saya merasa sulit untuk tenang setelah sesuatu membuat saya gelisah.",
        "Saya merasa mulut saya kering.",
        "Saya tidak dapat merasakan hal-hal positif.",
        "Saya mengalami kesulitan bernafas (misal: napas cepat, sulit bernafas tanpa aktivitas fisik).",
        "Saya merasa sulit untuk memulai sesuatu.",
        "Saya cenderung bereaksi berlebihan terhadap situasi.",
        "Saya gemetar (misal: tangan).",
        "Saya merasa menggunakan banyak energi untuk melakukan sesuatu.",
        "Saya khawatir akan situasi di mana saya mungkin panik dan mempermalukan diri sendiri.",
        "Saya merasa tidak ada yang bisa saya harapkan.",
        "Saya merasa mudah tersinggung.",
        "Saya merasa sulit untuk rileks.",
        "Saya merasa sedih dan depresi.",
        "Saya tidak toleran terhadap gangguan pada aktivitas saya.",
        "Saya merasa hampir panik.",
        "Saya merasa tidak antusias terhadap apa pun.",
        "Saya merasa tidak berharga sebagai pribadi.",
        "Saya merasa mudah tersinggung.",
        "Saya merasa sulit untuk tenang.",
        "Saya merasa takut tanpa alasan yang jelas.",
        "Saya merasa hidup tidak berarti."
    ]
    dass_options = ["Tidak Pernah", "Kadang-kadang", "Cukup Sering", "Sangat Sering"]
    dass_scores = [0, 1, 2, 3]

    # PCL-5
    pcl_questions = [
        "Mengalami kenangan yang mengganggu, berulang, dan tidak diinginkan tentang peristiwa traumatis?",
        "Mengalami mimpi buruk yang berulang tentang peristiwa traumatis?",
        "Mengalami kilas balik (flashback) seolah-olah peristiwa traumatis terjadi lagi?",
        "Merasa sangat terganggu ketika diingatkan pada peristiwa traumatis?",
        "Menghindari pikiran, perasaan, atau percakapan tentang peristiwa traumatis?",
        "Menghindari tempat, orang, atau aktivitas yang mengingatkan pada peristiwa traumatis?",
        "Kesulitan mengingat bagian penting dari peristiwa traumatis?",
        "Keyakinan negatif yang berlebihan tentang diri sendiri, orang lain, atau dunia?",
        "Menyalahkan diri sendiri atau orang lain atas peristiwa traumatis?",
        "Perasaan negatif yang terus-menerus (misal: takut, marah, bersalah, malu)?",
        "Kehilangan minat pada aktivitas yang sebelumnya disukai?",
        "Merasa terasing dari orang lain?",
        "Tidak mampu merasakan emosi positif (misal: bahagia, cinta)?",
        "Perilaku mudah marah, ledakan kemarahan, atau perilaku merusak?",
        "Perilaku sembrono atau merusak diri sendiri?",
        "Waspada berlebihan atau mudah terkejut?",
        "Kesulitan berkonsentrasi?",
        "Kesulitan tidur?",
        "Mimpi buruk atau gangguan tidur?",
        "Reaksi fisik kuat saat diingatkan pada peristiwa traumatis?"
    ]
    pcl_options = ["Tidak Pernah", "Jarang", "Kadang-kadang", "Sering", "Sangat Sering"]
    pcl_scores = [0, 1, 2, 3, 4]

    # Card UI
    def card(title, desc, key, on_click):
        st.markdown(f'''
        <div class="selfcheck-card">
            <div>
                <b>{title}</b><br>
                <span style="color:#888;">{desc}</span>
            </div>
            <form action="#">
                <button class="selfcheck-btn" type="button" onclick="window.location.hash='{key}'">Mulai</button>
            </form>
        </div>
        ''', unsafe_allow_html=True)
        if st.button(f"Mulai {title}", key=f"btn_{key}"):
            st.session_state['selfcheck_form'] = key

    if st.session_state['selfcheck_form'] is None:
        card("GHQ-12 (General Health Questionnaire)", "Cocok untuk pemantauan kondisi emosional sehari-hari", "ghq12", lambda: None)
        card("DASS-21 (Depression Anxiety Stress Scale)", "Untuk mendeteksi gangguan psikologis yang mungkin dirasakan", "dass21", lambda: None)
        card("PCL-5 (PTSD Checklist for DSM-5)", "Untuk mendeteksi gangguan psikologis yang mungkin dirasakan", "pcl5", lambda: None)

    # GHQ-12 FORM (step-by-step, Likert, UI match)
    if st.session_state['selfcheck_form'] == "ghq12":
        if 'ghq12_answers' not in st.session_state:
            st.session_state['ghq12_answers'] = [None] * 12
        if 'ghq12_page' not in st.session_state:
            st.session_state['ghq12_page'] = 0

        def next_ghq12():
            st.session_state['ghq12_page'] += 1

        def prev_ghq12():
            st.session_state['ghq12_page'] -= 1

        def reset_ghq12():
            st.session_state['ghq12_answers'] = [None] * 12
            st.session_state['ghq12_page'] = 0
            reset_selfcheck()

        page = st.session_state['ghq12_page']
        answers = st.session_state['ghq12_answers']

        st.markdown("""
        <div style='margin-bottom:1em;'>
            <span style='font-size:1.3em;font-weight:700;'>Self-Check</span><br>
            <span style='font-size:1.1em;color:#888;'>GHQ-12 (General Health Questionnaire)</span>
        </div>
        <div style='height:6px;width:100%;background:#eee;border-radius:4px;overflow:hidden;margin-bottom:1.5em;'>
            <div style='height:100%;width:{}%;background:#a68cf1;'></div>
        </div>
        """.format(int((page+1)/12*100)), unsafe_allow_html=True)

        st.markdown(f"**{page+1}. {ghq_questions[page]}**")
        ans = st.radio("", ghq_options, index=answers[page] if answers[page] is not None else 0, key=f"ghq12_q{page}_step")
        answers[page] = ghq_options.index(ans)

        col1, col2 = st.columns([1,1])
        with col1:
            if page > 0:
                st.button("Sebelumnya", on_click=prev_ghq12)
        with col2:
            if page < 11:
                st.button("Selanjutnya", on_click=next_ghq12)
            else:
                if st.button("Lihat Hasil"):
                    st.session_state['ghq12_done'] = True

        # Result page
        if st.session_state.get('ghq12_done', False):
            total = sum(answers)
            if total <= 11:
                risk = "Rendah"
                color = "#6ee7b7"
                desc = "Hasil ini menunjukkan tidak ada tekanan psikologis yang signifikan. Tetap jaga kesehatan mental Anda."
            elif total <= 20:
                risk = "Sedang"
                color = "#facc15"
                desc = "Hasil ini menunjukkan adanya tekanan psikologis sedang. Disarankan untuk menggunakan coping tools di bawah ini."
            else:
                risk = "Tinggi"
                color = "#f87171"
                desc = "Hasil ini menunjukkan adanya tekanan psikologis tinggi. Pertimbangkan untuk mencari bantuan profesional."
            st.markdown("""
            <div style='text-align:center;margin-top:2em;'>
                <span style='font-size:1.3em;font-weight:700;'>Hasil Tes</span><br>
                <span style='font-size:1.1em;color:#888;'>GHQ-12 (General Health Questionnaire)</span>
            </div>
            <div style='display:flex;justify-content:center;margin-top:1.5em;'>
                <table style='border-radius:12px;overflow:hidden;box-shadow:0 2px 8px #eee;'>
                    <tr style='background:#f3f3fa;'>
                        <th style='padding:12px 32px;font-size:1.1em;'>Kondisi resiko</th>
                        <th style='padding:12px 32px;font-size:1.1em;'>Skor</th>
                    </tr>
                    <tr style='background:{};'>
                        <td style='padding:12px 32px;text-align:center;font-weight:700;color:#333;'>{}</td>
                        <td style='padding:12px 32px;text-align:center;font-weight:700;color:#333;'>{}</td>
                    </tr>
                </table>
            </div>
            <div style='margin:2em 0 1em 0;text-align:center;color:#444;'>{}</div>
            <div style='display:flex;justify-content:center;gap:1.5em;'>
                <div style='background:#f3f3fa;padding:18px 24px;border-radius:12px;min-width:180px;max-width:220px;text-align:center;'>
                    <img src='https://img.icons8.com/color/48/brain.png' style='margin-bottom:8px;'/><br>
                    <b>Mood Journal Analyzer</b><br><span style='color:#888;'>Catat dan analisis perasaanmu</span>
                </div>
                <div style='background:#f3f3fa;padding:18px 24px;border-radius:12px;min-width:180px;max-width:220px;text-align:center;'>
                    <img src='https://img.icons8.com/color/48/book-shelf.png' style='margin-bottom:8px;'/><br>
                    <b>Educational Resources</b><br><span style='color:#888;'>Pelajari tips dan informasi seputar kesehatan mental</span>
                </div>
            </div>
            <div style='margin-top:2em;text-align:center;'>
                <button onclick='window.location.reload()' style='background:#a68cf1;color:#fff;padding:12px 48px;border-radius:8px;font-size:1.1em;font-weight:600;border:none;'>Selesai</button>
            </div>
            """.format(color, risk, total, desc), unsafe_allow_html=True)
            if st.button("Kembali ke Menu Self-Check"):
                reset_ghq12()
                st.session_state['ghq12_done'] = False

    # DASS-21 FORM
    if st.session_state['selfcheck_form'] == "dass21":
        st.header("DASS-21 (Depression Anxiety Stress Scale)")
        dass_answers = []
        with st.form("dass21_form"):
            for i, q in enumerate(dass_questions):
                ans = st.radio(f"{i+1}. {q}", dass_options, key=f"dass21_q{i}")
                dass_answers.append(dass_scores[dass_options.index(ans)])
            submitted = st.form_submit_button("Lihat Hasil")
        if submitted:
            # DASS-21: 7 pertanyaan per subskala (Depresi, Kecemasan, Stres)
            dep = sum(dass_answers[0:7])
            anx = sum(dass_answers[7:14])
            strss = sum(dass_answers[14:21])
            def cat(val, scale):
                if scale == 'dep':
                    if val <= 4: return 'Normal'
                    elif val <= 6: return 'Ringan'
                    elif val <= 10: return 'Sedang'
                    elif val <= 13: return 'Berat'
                    else: return 'Sangat Berat'
                if scale == 'anx':
                    if val <= 3: return 'Normal'
                    elif val <= 5: return 'Ringan'
                    elif val <= 7: return 'Sedang'
                    elif val <= 9: return 'Berat'
                    else: return 'Sangat Berat'
                if scale == 'strss':
                    if val <= 7: return 'Normal'
                    elif val <= 9: return 'Ringan'
                    elif val <= 12: return 'Sedang'
                    elif val <= 16: return 'Berat'
                    else: return 'Sangat Berat'
            st.markdown(f"**Depresi:** {dep} ({cat(dep, 'dep')})")
            st.markdown(f"**Kecemasan:** {anx} ({cat(anx, 'anx')})")
            st.markdown(f"**Stres:** {strss} ({cat(strss, 'strss')})")
            st.button("Kembali", on_click=reset_selfcheck)

    # PCL-5 FORM
    if st.session_state['selfcheck_form'] == "pcl5":
        st.header("PCL-5 (PTSD Checklist for DSM-5)")
        pcl_answers = []
        with st.form("pcl5_form"):
            for i, q in enumerate(pcl_questions):
                ans = st.radio(f"{i+1}. {q}", pcl_options, key=f"pcl5_q{i}")
                pcl_answers.append(pcl_scores[pcl_options.index(ans)])
            submitted = st.form_submit_button("Lihat Hasil")
        if submitted:
            total = sum(pcl_answers)
            if total <= 32:
                risk = "Risiko Rendah"
                color = "#6ee7b7"
            else:
                risk = "Risiko Tinggi"
                color = "#f87171"
            st.markdown(f"**Total Skor:** {total}")
            st.markdown(f"<div style='background:{color};padding:12px 18px;border-radius:8px;'><b>{risk}</b></div>", unsafe_allow_html=True)
            st.button("Kembali", on_click=reset_selfcheck)

elif page == "Peer Support Forum":

    st.markdown("""
    <style>
    .forum-list-card {
        background: #f8f6ff;
        border-radius: 18px;
        padding: 18px 18px 12px 18px;
        margin-bottom: 18px;
        box-shadow: 0 2px 8px rgba(120, 120, 180, 0.08);
        cursor: pointer;
        transition: box-shadow 0.2s;
    }
    .forum-list-card:hover {
        box-shadow: 0 4px 16px #e0e0ff;
    }
    .forum-title {
        font-weight: 700;
        font-size: 1.1em;
        margin-bottom: 2px;
    }
    .forum-content {
        color: #888;
        font-size: 0.98em;
        margin-bottom: 10px;
    }
    .forum-meta {
        display: flex;
        gap: 18px;
        color: #a68cf1;
        font-size: 1em;
        align-items: center;
        margin-bottom: 0.2em;
    }
    .forum-reply-card {
        background: #f3f3fa;
        border-radius: 14px;
        padding: 14px 18px 10px 18px;
        margin-bottom: 12px;
        box-shadow: 0 1px 4px #eee;
    }
    .forum-reply-meta {
        color: #a68cf1;
        font-size: 0.95em;
        margin-top: 4px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .forum-bottom-bar {
        position: fixed;
        left: 0; right: 0; bottom: 0;
        background: #fff;
        box-shadow: 0 -2px 12px #eee;
        padding: 12px 18px;
        z-index: 100;
    }
    </style>
    """, unsafe_allow_html=True)

    # In-memory storage for demo (session_state)
    if 'forum_posts' not in st.session_state:
        st.session_state['forum_posts'] = [
            {
                'title': 'Sulit Menyampaikan pada Keluarga',
                'content': 'Aku ingin cerita ke keluarga tentang kekerasan seksual yang kualami. Tapi aku takut mereka tidak akan mengerti atau malah menyalahkanku. Jadi sampai sekarang, aku simpan sendiri.',
                'likes': 500,
                'replies': [
                    {'author': 'Anonymous', 'content': 'Aku paham banget rasak takut itu. Aku juga dulu ragu cerita ke keluarga karena khawatir mereka salah paham. Kadang memang lebih nyaman mulai cerita ke orang yang kita percaya dulu, misalnya teman atau konselor.', 'likes': 30},
                    {'author': 'Anonymous', 'content': 'Kamu sudah sangat berani bisa menuliskan ini di sini, ingat, kepedulian itu bukan sekiranya. Kalau suatu saat kamu siap bicara ke keluarga, pilih waktu yang tepat dan orang yang kira-kira bersedia lebih mendengar.', 'likes': 43},
                    {'author': 'Anonymous', 'content': 'Aku juga pernah merasa takut disalahkan kok, jadi aku mulai dengan menulis dulu seperti kamu. Baca-baca kisah orang lain di forum ini lumayan membantu perasaan. Mungkin nanti juga bisa dibantu kakak konselor karena mereka selalu untuk napengin.', 'likes': 11}
                ]
            },
            {
                'title': 'Takut Setelah Mengalami Kekerasan',
                'content': 'Aku masih sering merasa takut setelah mengalami kekerasan seksual dari orang yang aku kenal. Rasanya sulit banget untuk percaya lagi pada orang lain, bahkan pada diriku.',
                'likes': 341,
                'replies': []
            },
            {
                'title': 'Perasaan Bersalah yang Sulit Hilang',
                'content': 'Sejak mengalami kekerasan seksual, hidupku banyak berubah. Aku jadi lebih tertutup, gampang cemas, dan sering menyalahkan diri sendiri. Aku tahu itu bukan salahku, tapi...',
                'likes': 670,
                'replies': []
            },
            {
                'title': 'Ingin Sembuh dari Trauma',
                'content': 'Aku ingin berbagi karena sampai sekarang aku masih membawa trauma kekerasan seksual yang pernah kualami. Kadang aku merasa sendiri dan tidak ada dukungan.',
                'likes': 490,
                'replies': []
            }
        ]
    if 'selected_post' not in st.session_state:
        st.session_state['selected_post'] = None
    if 'search_forum' not in st.session_state:
        st.session_state['search_forum'] = ''
    if 'reply_likes' not in st.session_state:
        st.session_state['reply_likes'] = {}

    def forum_list_ui():
        st.markdown("<h3 style='margin-bottom:0.5em;'>Peer Support Forum</h3>", unsafe_allow_html=True)
        st.markdown("<div style='color:#888;margin-bottom:1.5em;'>Forum komunitas anonim, suportif, dan aman untuk berbagi cerita, memberi & menerima dukungan.</div>", unsafe_allow_html=True)
    search = st.text_input("", value=st.session_state['search_forum'], key="search_forum", label_visibility="collapsed", placeholder="Cari cerita...", help="Cari berdasarkan judul atau isi cerita")
    # Do NOT assign to st.session_state['search_forum'] here, as Streamlit manages it automatically via the widget key
    filtered = [p for p in st.session_state['forum_posts'] if search.lower() in p['title'].lower() or search.lower() in p['content'].lower()]
    for idx, post in enumerate(filtered):
        with st.container():
            st.markdown(f"""
<div class='forum-list-card' style='margin-bottom:10px;'>
    <div class='forum-title'>{post['title']}</div>
    <div class='forum-content'>{post['content'][:90]}{'...' if len(post['content'])>90 else ''}</div>
    <div class='forum-meta'>
        <span>❤️ {post['likes']}</span>
        <span>💬 {len(post['replies'])}</span>
    </div>
</div>
""", unsafe_allow_html=True)
            if st.button("", key=f"baca_{idx}", help=post['title'], args=(), kwargs={}, use_container_width=True):
                st.session_state['selected_post'] = idx
                st.experimental_rerun()
    # New post form at bottom
    st.markdown("<hr style='margin:1.5em 0 0.5em 0;'>", unsafe_allow_html=True)
    with st.form("new_story_form", clear_on_submit=True):
        cols = st.columns([8,2])
        with cols[0]:
            new_content = st.text_input("", max_chars=200, placeholder="Mau berbagi cerita?", label_visibility="collapsed")
        with cols[1]:
            submitted = st.form_submit_button("✈️", use_container_width=True)
        if submitted and new_content.strip():
            st.session_state['forum_posts'].insert(0, {
                'title': new_content[:40] + ("..." if len(new_content)>40 else ""),
                'content': new_content.strip(),
                'likes': 0,
                'replies': []
            })
            st.success("Cerita berhasil diposting!")
            st.experimental_rerun()

    def forum_detail_ui(idx):
        post = st.session_state['forum_posts'][idx]
        st.markdown(f"<div class='forum-list-card' style='margin-bottom:0.5em;'><div class='forum-title'>{post['title']}</div><div class='forum-content'>{post['content']}</div><div class='forum-meta'><span>❤️ {post['likes']}</span><span>💬 {len(post['replies'])}</span></div></div>", unsafe_allow_html=True)
        if st.button(f"❤️ {post['likes']}", key=f"like_post_{idx}", help="Like", use_container_width=True):
            st.session_state['forum_posts'][idx]['likes'] += 1
            st.experimental_rerun()
        st.markdown("<h4 style='margin-top:1.5em;'>Balasan</h4>", unsafe_allow_html=True)
        for ridx, reply in enumerate(post['replies']):
            reply_key = f"reply_like_{idx}_{ridx}"
            if reply_key not in st.session_state['reply_likes']:
                st.session_state['reply_likes'][reply_key] = reply.get('likes', 0)
            st.markdown(f"<div class='forum-reply-card'><b>Anonymous</b><br><span style='color:#444'>{reply['content']}</span><div class='forum-reply-meta'>", unsafe_allow_html=True)
            cols = st.columns([1,8])
            with cols[0]:
                if st.button(f"❤️ {reply.get('likes',0)}", key=f"like_reply_{idx}_{ridx}", help="Like balasan", use_container_width=True):
                    st.session_state['forum_posts'][idx]['replies'][ridx]['likes'] = reply.get('likes',0) + 1
                    st.experimental_rerun()
            with cols[1]:
                st.write("")
            st.markdown("</div></div>", unsafe_allow_html=True)
        # New reply form at bottom
        st.markdown("<hr style='margin:1em 0 0.5em 0;'>", unsafe_allow_html=True)
        with st.form(f"reply_form_{idx}", clear_on_submit=True):
            cols = st.columns([8,2])
            with cols[0]:
                reply_content = st.text_input("", max_chars=200, placeholder="Balas", label_visibility="collapsed")
            with cols[1]:
                reply_submitted = st.form_submit_button("✈️", use_container_width=True)
            if reply_submitted and reply_content.strip():
                st.session_state['forum_posts'][idx]['replies'].append({
                    'author': 'Anonymous',
                    'content': reply_content.strip(),
                    'likes': 0
                })
                st.success("Balasan berhasil dikirim!")
                st.experimental_rerun()
        if st.button("⬅️ Kembali ke Forum", key=f"back_{idx}", use_container_width=True):
            st.session_state['selected_post'] = None
            st.experimental_rerun()

    if st.session_state['selected_post'] is None:
        forum_list_ui()
    else:
        forum_detail_ui(st.session_state['selected_post'])

elif page == "Educational Resources":
    st.title("Educational Resources")
    st.markdown("""
    Materi edukasi berupa artikel, video, dan panduan praktis yang telah direview oleh tim psikolog untuk mendorong pemulihan yang mandiri, sadar, dan berkelanjutan.
    """)

    # Dummy data for educational resources
    resources = [
        {
            'title': 'Mengenal Persetujuan (Consent): Hak Atas Tubuhmu',
            'desc': 'Persetujuan berarti selalu, secara sadar dan sukarela, kapanpun, termasuk dalam relasi seksual atau kekerasan. Kamu berhak atas tubuhmu, dan kamu boleh bilang tidak kapan saja.',
            'img': 'https://img.icons8.com/color/96/like--v1.png'
        },
        {
            'title': 'Apa yang Harus Dilakukan Jika Mengalami Kekerasan Seksual?',
            'desc': 'Catatan kekerasan seksual, bantuan untuk aman, didampingi, dan diterima. Tidak perlu menanggung sendirian, ada bantuan dan layanan yang bisa membantu kamu pulih.',
            'img': 'https://img.icons8.com/color/96/standing-man.png'
        },
        {
            'title': 'Trigger Trauma: Apa yang Harus Kamu Ketahui',
            'desc': 'Trigger adalah hal-hal yang mengingatkan pada pengalaman buruk. Kenali dan atasi, memahami trigger membantu korban merasa lebih siap dan aman dalam proses pemulihan.',
            'img': 'https://img.icons8.com/color/96/crying.png'
        },
        {
            'title': 'Mengenali Pelecehan Seksual di Dunia Digital',
            'desc': 'Semua perilaku pelecehan seksual tanpa persetujuan, pengiriman gambar yang mengganggu, merendahkan, atau permintaan yang tidak pantas. Ikuti edukasi perlindungan digital, ketahui resikonya.',
            'img': 'https://img.icons8.com/color/96/online-support.png'
        },
        {
            'title': 'Memahami Trauma dan Langkah Awal Pemulihan Diri',
            'desc': 'Trauma adalah respons emosional terhadap pengalaman yang mengganggu. Kenali gejala, cari dukungan, dan pelajari langkah awal pemulihan diri.',
            'img': 'https://img.icons8.com/color/96/meditation-guru.png'
        }
    ]

    st.markdown("""
        <style>
        .edu-card {
            background: #f8f6ff;
            border-radius: 18px;
            padding: 18px 18px 18px 18px;
            margin-bottom: 18px;
            box-shadow: 0 2px 8px rgba(120, 120, 180, 0.08);
            display: flex;
            align-items: flex-start;
        }
        .edu-img {
            width: 64px;
            height: 64px;
            margin-right: 18px;
            border-radius: 12px;
            background: #fff;
            object-fit: contain;
        }
        .edu-content {
            flex: 1;
        }
        .edu-title {
            font-weight: 700;
            font-size: 1.1em;
            margin-bottom: 4px;
        }
        .edu-desc {
            color: #666;
            font-size: 0.98em;
        }
        </style>
    """, unsafe_allow_html=True)

    for res in resources:
        st.markdown(f'''
        <div class="edu-card">
            <img src="{res['img']}" class="edu-img"/>
            <div class="edu-content">
                <div class="edu-title">{res['title']}</div>
                <div class="edu-desc">{res['desc']}</div>
            </div>
        </div>
        ''', unsafe_allow_html=True)