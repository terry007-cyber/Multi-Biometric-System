# Final "Save-to-Disk" Version
import os
import uuid
from flask import Flask, request, jsonify, render_template
import json
from PIL import Image
import numpy as np
import psycopg2
import face_recognition

app = Flask(__name__)
app.secret_key = 'a_secure_random_secret_string_for_production'

UPLOAD_FOLDER = 'temp_uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

DB_NAME = "biometric_system"
DB_USER = "postgres"
DB_PASS = "admin" # <-- IMPORTANT! Make sure this is your actual password.
DB_HOST = "localhost"
DB_PORT = "5432"

@app.route('/')
def home():
    return render_template('index.html')

# NO /test route needed anymore

@app.route('/register', methods=['POST'])
def register_user():
    if 'image' not in request.files or 'full_name' not in request.form:
        return jsonify({"status": "error", "message": "Missing form data."}), 400
        
    image_file = request.files['image']
    full_name = request.form['full_name']
    
    filename = str(uuid.uuid4()) + os.path.splitext(image_file.filename)[1]
    temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    try:
        image_file.save(temp_filepath)
        pil_image = Image.open(temp_filepath)
        rgb_image = pil_image.convert('RGB')
        numpy_image = np.array(rgb_image)
        face_encodings = face_recognition.face_encodings(numpy_image)
        
        if len(face_encodings) == 0:
            return jsonify({"status": "error", "message": "Registration failed: No face detected."}), 400
        elif len(face_encodings) > 1:
            return jsonify({"status": "error", "message": "Registration failed: More than one face detected."}), 400
            
        biometric_template_string = json.dumps(face_encodings[0].tolist())
    except Exception as e:
        return jsonify({"status": "error", "message": f"Image processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)

    conn = None
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASS, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        insert_script = "INSERT INTO users (full_name, biometric_template) VALUES (%s, %s)"
        insert_values = (full_name, biometric_template_string)
        cur.execute(insert_script, insert_values)
        conn.commit()
        cur.close()
        return jsonify({"status": "success", "message": f"User '{full_name}' registered successfully."}), 201
    except Exception as error:
        return jsonify({"status": "error", "message": f"Database error: {str(error)}"}), 500
    finally:
        if conn is not None:
            conn.close()

@app.route('/identify', methods=['POST'])
def identify_user():
    if 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image file provided."}), 400
    
    image_to_check = request.files['image']
    
    filename = str(uuid.uuid4()) + os.path.splitext(image_to_check.filename)[1]
    temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        image_to_check.save(temp_filepath)
        pil_image = Image.open(temp_filepath)
        rgb_image = pil_image.convert('RGB')
        numpy_image = np.array(rgb_image)
        unknown_encodings = face_recognition.face_encodings(numpy_image)

        if len(unknown_encodings) == 0:
            return jsonify({"status": "success", "message": "No face found in the provided image."}), 200
        
        unknown_encoding = unknown_encodings[0]
    except Exception as e:
        return jsonify({"status": "error", "message": f"Image processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)

    conn = None
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASS, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        cur.execute("SELECT id, full_name, biometric_template FROM users")
        all_users = cur.fetchall()
        cur.close()

        if not all_users:
             return jsonify({"status": "success", "message": "No users registered in the system."}), 200

        known_encodings = [np.array(json.loads(user[2])) for user in all_users]
        user_data = [{"id": user[0], "full_name": user[1]} for user in all_users]
        matches = face_recognition.compare_faces(known_encodings, unknown_encoding)

        for i, match in enumerate(matches):
            if match:
                return jsonify({"status": "success", "message": "Match found.", "user": user_data[i]}), 200
        
        return jsonify({"status": "success", "message": "No match found."}), 200
    except Exception as error:
        return jsonify({"status": "error", "message": f"Database error: {str(error)}"}), 500
    finally:
        if conn is not None:
            conn.close()

if __name__ == '__main__':
    app.run(port=5001, debug=True)
