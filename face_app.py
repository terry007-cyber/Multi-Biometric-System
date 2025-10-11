# -----------------------------------------------------------------------------
# Face Recognition System - Backend (Final Version with Visualizer)
# -----------------------------------------------------------------------------

# --- Core Flask and Utility Imports ---
import os
import uuid
import json
from flask import Flask, request, jsonify, render_template, send_file

# --- Image Processing Libraries ---
import numpy as np
import cv2 # We now need OpenCV for drawing boxes and text

# --- Database and Environment Variable Libraries ---
import psycopg2 

# --- Biometric Library ---
import face_recognition

# --- Load Environment Variables ---

# -----------------------------------------------------------------------------
# --- Application Setup and Configuration ---
# -----------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = 'a_secure_random_secret_string_for_production'
UPLOAD_FOLDER = 'temp_uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# -----------------------------------------------------------------------------
# --- Database Connection Details ---
# -----------------------------------------------------------------------------
DB_NAME = "biometric_system"
DB_USER = "postgres"
DB_PASS = "***"# <-- IMPORTANT: REPLACE "admin" WITH THE PASSWORD YOU CREATED!
DB_HOST = "localhost"
DB_PORT = "5432"

# -----------------------------------------------------------------------------
# --- Main Application Endpoints ---
# -----------------------------------------------------------------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/register', methods=['POST'])
def register_user():
    # This function is now clean and compact
    if 'image' not in request.files or 'full_name' not in request.form:
        return jsonify({"status": "error", "message": "Missing form data."}), 400
    image_file, full_name = request.files['image'], request.form['full_name']
    filename = str(uuid.uuid4()) + os.path.splitext(image_file.filename)[1]
    temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    try:
        image_file.save(temp_filepath)
        numpy_image = face_recognition.load_image_file(temp_filepath)
        face_locations = face_recognition.face_locations(numpy_image, model="cnn")
        if len(face_locations) != 1:
            return jsonify({"status": "error", "message": f"Registration failed: Found {len(face_locations)} faces. Please upload a photo of one person."}), 400
        face_encodings = face_recognition.face_encodings(numpy_image, known_face_locations=face_locations)
        if not face_encodings:
             return jsonify({"status": "error", "message": "Registration failed: Face was not clear enough to create a template."}), 400
        biometric_template_string = json.dumps(face_encodings[0].tolist())
    except Exception as e:
        return jsonify({"status": "error", "message": f"Image processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath): os.remove(temp_filepath)
    conn = None
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASS, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        cur.execute("INSERT INTO users (full_name, biometric_template) VALUES (%s, %s)", (full_name, biometric_template_string))
        conn.commit()
        cur.close()
        return jsonify({"status": "success", "message": f"User '{full_name}' registered successfully."}), 201
    except Exception as error:
        return jsonify({"status": "error", "message": f"Database error: {str(error)}"}), 500
    finally:
        if conn is not None: conn.close()

@app.route('/identify', methods=['POST'])
def identify_user():
    # This function is also clean and compact
    if 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image file provided."}), 400
    image_to_check = request.files['image']
    filename = str(uuid.uuid4()) + os.path.splitext(image_to_check.filename)[1]
    temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    try:
        image_to_check.save(temp_filepath)
        numpy_image = face_recognition.load_image_file(temp_filepath)
        face_locations = face_recognition.face_locations(numpy_image, model="cnn")
        if not face_locations:
            return jsonify({"status": "success", "message": "No face found in the provided image."}), 200
        unknown_encodings = face_recognition.face_encodings(numpy_image, known_face_locations=face_locations)
        if not unknown_encodings:
            return jsonify({"status": "success", "message": "Face detected, but not clear enough to identify."}), 200
        unknown_encoding = unknown_encodings[0]
    except Exception as e:
        return jsonify({"status": "error", "message": f"Image processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath): os.remove(temp_filepath)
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
        if conn is not None: conn.close()

# -----------------------------------------------------------------------------
# --- NEW: Visual Diagnostic Tool Endpoint ---
# -----------------------------------------------------------------------------
@app.route('/visualize_tool')
def visualize_tool_page():
    """Serves the new HTML page for the visualizer tool."""
    return render_template('visualizer.html') # We will create this file

@app.route('/visualize_match', methods=['POST'])
def visualize_match():
    # This is the powerful backend logic you wrote
    if 'image_known' not in request.files or 'image_unknown' not in request.files:
        return jsonify({"status": "error", "message": "Missing one or both image files."}), 400
    image_known_file, image_unknown_file = request.files['image_known'], request.files['image_unknown']
    known_filepath = os.path.join(app.config['UPLOAD_FOLDER'], str(uuid.uuid4()))
    unknown_filepath = os.path.join(app.config['UPLOAD_FOLDER'], str(uuid.uuid4()))
    output_filepath = os.path.join(app.config['UPLOAD_FOLDER'], str(uuid.uuid4()) + ".jpg")
    try:
        image_known_file.save(known_filepath)
        image_unknown_file.save(unknown_filepath)
        img_known = face_recognition.load_image_file(known_filepath)
        loc_known = face_recognition.face_locations(img_known, model="cnn")
        enc_known = face_recognition.face_encodings(img_known, known_face_locations=loc_known)
        img_unknown = face_recognition.load_image_file(unknown_filepath)
        loc_unknown = face_recognition.face_locations(img_unknown, model="cnn")
        enc_unknown = face_recognition.face_encodings(img_unknown, known_face_locations=loc_unknown)
        if not enc_known or not enc_unknown:
            return jsonify({"status": "error", "message": "Could not find a clear face in one or both images."}), 400
        distance = face_recognition.face_distance([enc_known[0]], enc_unknown[0])[0]
        is_match = distance < 0.6
        cv_img_known = cv2.cvtColor(cv2.imread(known_filepath), cv2.COLOR_BGR2RGB)
        cv_img_unknown = cv2.cvtColor(cv2.imread(unknown_filepath), cv2.COLOR_BGR2RGB)
        (top, right, bottom, left) = loc_known[0]
        cv2.rectangle(cv_img_known, (left, top), (right, bottom), (0, 255, 0), 2)
        (top, right, bottom, left) = loc_unknown[0]
        cv2.rectangle(cv_img_unknown, (left, top), (right, bottom), (0, 0, 255), 2)
        h1, w1, _ = cv_img_known.shape; h2, w2, _ = cv_img_unknown.shape
        combined_img = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
        combined_img[:h1, :w1, :] = cv_img_known; combined_img[:h2, w1:w1+w2, :] = cv_img_unknown
        text = f"Face Distance: {distance:.4f}"; result_text = f"Result: {'MATCH' if is_match else 'NO MATCH'}"
        color = (0, 255, 0) if is_match else (255, 0, 0)
        cv2.putText(combined_img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(combined_img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(combined_img, result_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(combined_img, result_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
        cv2.imwrite(output_filepath, cv2.cvtColor(combined_img, cv2.COLOR_RGB2BGR))
        # Send the file, and then clean it up after the request is complete
        return send_file(output_filepath, mimetype='image/jpeg', as_attachment=False)
    except Exception as e:
        return jsonify({"status": "error", "message": f"An error occurred: {str(e)}"}), 500
    finally:
        # CLEANUP: Delete all three temporary files
        if os.path.exists(known_filepath): os.remove(known_filepath)
        if os.path.exists(unknown_filepath): os.remove(unknown_filepath)
        if os.path.exists(output_filepath):
             # A small delay might be needed for the file to be sent before deletion on some systems
             # For a production app, a background cleanup task is better.
             # For our purpose, we'll just try to remove it.
             try:
                 os.remove(output_filepath)
             except Exception as e:
                 print(f"Error removing output file: {e}")

# -----------------------------------------------------------------------------
# --- Main Execution Block ---
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    app.run(port=5001, debug=True)