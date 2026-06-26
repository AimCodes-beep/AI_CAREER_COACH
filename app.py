from flask import Flask, render_template, request, jsonify
import joblib, json, os, numpy
import psycopg2
from psycopg2.extras import RealDictCursor
from groq import Groq
from config import Config
import re
app = Flask(__name__)

# ── Groq Client ───────────────────────────────────────────────────────
groq_client = Groq(api_key=Config.GROQ_API_KEY)

# ── Load ML Model & Encoders ──────────────────────────────────────────
model    = joblib.load('model/randomforest_model.pkl')
le_exp   = joblib.load('model/le_experience.pkl')
le_title = joblib.load('model/le_jobtitle.pkl')
oe_loc   = joblib.load('model/oe_location.pkl')
oe_size  = joblib.load('model/oe_compsize.pkl')

with open('model/options.json') as f:
    OPTIONS = json.load(f)

# ── DB Helper ─────────────────────────────────────────────────────────
def get_db():
    return psycopg2.connect(Config.DATABASE_URL, connect_timeout=10)

# ── Create Tables ─────────────────────────────────────────────────────
def init_db():
    conn = get_db()
    cur  = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS resumes_data(
            id             SERIAL PRIMARY KEY,
            name           VARCHAR(100)  NOT NULL,
            email          VARCHAR(150)  NOT NULL UNIQUE,
            qualification  VARCHAR(100)  NOT NULL,
            resume_text    TEXT,
            ai_feedback    TEXT,
            submitted_at   TIMESTAMP DEFAULT NOW()
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS salary_predictions_data (
            id               SERIAL PRIMARY KEY,
            job_title        VARCHAR(100)  NOT NULL,
            experience_level VARCHAR(5)    NOT NULL,
            company_location VARCHAR(5)    NOT NULL,
            company_size     VARCHAR(3)    NOT NULL,
            predicted_salary NUMERIC(12,2) NOT NULL,
            predicted_at     TIMESTAMP DEFAULT NOW()
        );
    """)
    conn.commit()
    cur.close()
    conn.close()
    print("DB tables ready!")

# ── Routes ────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/resume')
def resume():
    return render_template('resume.html')

@app.route('/salary')
def salary():
    return render_template('salary.html', options=OPTIONS)

# ── POST: Analyze Resume ──────────────────────────────────────────────
@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data          = request.json
        name          = data.get('name', '').strip()
        email         = data.get('email', '').strip()
        qualification = data.get('qualification', '').strip()
        resume_text   = data.get('resume_text', '').strip()

        if not name or not email or not qualification or not resume_text:
            return jsonify({'error': 'All fields are mandatory'}),400
        elif len(email) >30:
            return jsonify({'error':'NO LNG EMAIL ALLOWED'}),400
        elif '@' not in email:
            return jsonify({'error':'email should contain @ '}),400
        elif not re.match(r'^[^@]+@[^@]+\.[^@]+$', email):
           return jsonify({'error': 'Invalid email format (e.g. abc@gmail.com)'})
        elif len(name) > 25:
            return jsonify({'error':'TOO LONG NAME'}),400
        resume_text = resume_text.replace('\x00', '').strip()

        if not resume_text:
            return jsonify({'error': 'Resume text is empty after processing. Please paste text manually.'}), 400

        # ✅ FIX: Truncate to 3000 chars to stay within Groq free tier limit
        resume_text_trimmed = resume_text[:3000]

        prompt = f"""You are an expert resume analyzer and career coach.

Candidate Information:
- Name: {name}
- Email: {email}
- Highest Qualification: {qualification}

Resume Content:
{resume_text_trimmed}

Please analyze and provide:
1. **Overall Score** (out of 10)
2. **Strengths** (bullet points)
3. **Weaknesses** (bullet points)
4. **Suggested Improvements** (bullet points)
5. **Best Matching Job Roles** (bullet points)
6. **Career Advice** based on their qualification

Be specific, practical, and encouraging."""

        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000
        )
        feedback = response.choices[0].message.content

        # ✅ FIX: Correct table name — resume_portal_data
        conn = get_db()
        cur  = conn.cursor()
        cur.execute("""
            INSERT INTO resumes_data
              (name, email, qualification, resume_text, ai_feedback)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id
        """, (name, email, qualification, resume_text[:5000], feedback))
        new_id = cur.fetchone()[0]
        conn.commit()
        cur.close()
        conn.close()

        return jsonify({'feedback': feedback, 'submission_id': new_id}), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── POST: Predict Salary ──────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data             = request.json
        job_title        = data.get('job_title', '').strip()
        experience_level = data.get('experience_level', '').strip()
        company_location = data.get('company_location', '').strip()
        company_size     = data.get('company_size', '').strip()

        if not job_title or not experience_level or not company_location or not company_size:
            return jsonify({'error': 'All fields are required'}), 400

        exp_enc   = le_exp.transform([experience_level])[0]
        title_enc = le_title.transform([job_title])[0]
        loc_enc   = oe_loc.transform([[company_location]])[0][0]
        size_enc  = oe_size.transform([[company_size]])[0][0]

        features = numpy.array([[loc_enc, size_enc, title_enc, exp_enc]])
        salary   = round(float(model.predict(features)[0]), 2)

        # ✅ FIX: Correct table name — salary_predictions_data
        conn = get_db()
        cur  = conn.cursor()
        cur.execute("""
            INSERT INTO salary_predictions_data
              (job_title, experience_level, company_location, company_size, predicted_salary)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id
        """, (job_title, experience_level, company_location, company_size, salary))
        new_id = cur.fetchone()[0]
        conn.commit()
        cur.close()
        conn.close()

        return jsonify({'salary': salary, 'prediction_id': new_id}), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500



@app.route('/api/resumes', methods=['GET'])
def get_resumes():
    try:
        conn = get_db()
        cur  = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute("SELECT * FROM resume_portal_data ORDER BY submitted_at DESC")
        rows = cur.fetchall()
        cur.close(); conn.close()
        return jsonify({'data': [dict(r) for r in rows]}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/resumes/<int:id>', methods=['GET'])
def get_resume_by_id(id):
    try:
        conn = get_db()
        cur  = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute("SELECT * FROM resume_portal_data WHERE id = %s", (id,))
        row = cur.fetchone()
        cur.close(); conn.close()
        if not row:
            return jsonify({'error': f'No record found with id {id}'}), 404
        return jsonify({'data': dict(row)}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predictions', methods=['GET'])
def get_predictions():
    try:
        conn = get_db()
        cur  = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute("SELECT * FROM salary_predictions_data ORDER BY predicted_at DESC")
        rows = cur.fetchall()
        cur.close(); conn.close()
        return jsonify({'data': [dict(r) for r in rows]}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predictions/<int:id>', methods=['GET'])
def get_prediction_by_id(id):
    try:
        conn = get_db()
        cur  = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute("SELECT * FROM salary_predictions_data WHERE id = %s", (id,))
        row = cur.fetchone()
        cur.close(); conn.close()
        if not row:
            return jsonify({'error': f'No record found with id {id}'}), 404
        return jsonify({'data': dict(row)}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    init_db()
    app.run(debug=Config.DEBUG)