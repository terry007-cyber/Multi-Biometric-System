# -----------------------------------------------------------------------------
# Iris Biometric System - Backend (Final, High-Accuracy Version)
# -----------------------------------------------------------------------------

# --- Core Flask and Utility Imports ---
import os
import uuid
import pickle
from flask import Flask, request, jsonify, render_template, send_file

# --- Image Processing and Biometric Library ---
import cv2
import numpy as np

# --- Database and Environment Variable Libraries ---
import psycopg2 

# -----------------------------------------------------------------------------
# --- Application Setup and Configuration ---
# -----------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = 'a_secure_random_secret_for_iris'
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
# --- Core Biometric Logic (Corrected and Upgraded) ---
# -----------------------------------------------------------------------------
orb = cv2.ORB_create(nfeatures=1500)

def create_iris_template(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None, None
    _, reflection_mask = cv2.threshold(img, 230, 255, cv2.THRESH_BINARY)
    healed_img = cv2.inpaint(img, reflection_mask, 3, cv2.INPAINT_NS)
    blurred_img = cv2.medianBlur(healed_img, 5)
    circles = cv2.HoughCircles(blurred_img, cv2.HOUGH_GRADIENT, dp=1.2, minDist=150, param1=100, param2=25, minRadius=30, maxRadius=80)
    if circles is None: return None, None
    circles = np.uint16(np.around(circles))
    i = circles[0, 0]
    x, y, r = i[0], i[1], i[2]
    mask = np.zeros_like(healed_img)
    cv2.circle(mask, (x, y), r, (255), thickness=cv2.FILLED)
    iris_only = cv2.bitwise_and(healed_img, healed_img, mask=mask)
    keypoints, descriptors = orb.detectAndCompute(iris_only, None)
    return keypoints, descriptors

# -----------------------------------------------------------------------------
# --- Main Application Endpoints ---
# -----------------------------------------------------------------------------
@app.route('/')
def home():
    return render_template('iris.html')

@app.route('/register', methods=['POST'])
def register_iris():
    # This function is unchanged
    if 'image' not in request.files or 'full_name' not in request.form:
        return jsonify({"status": "error", "message": "Missing form data."}), 400
    image_file, full_name = request.files['image'], request.form['full_name']
    temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], str(uuid.uuid4()))
    try:
        image_file.save(temp_filepath)
        keypoints, descriptors = create_iris_template(temp_filepath)
        if descriptors is None or len(descriptors) < 80:
            return jsonify({"status": "error", "message": "Could not detect a clear iris."}), 400
        template_data = pickle.dumps(descriptors)
    except Exception as e:
        return jsonify({"status": "error", "message": f"Processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath): os.remove(temp_filepath)
    conn = None
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASS, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        cur.execute("INSERT INTO iris_users (full_name, iris_template) VALUES (%s, %s)", (full_name, psycopg2.Binary(template_data)))
        conn.commit()
        cur.close()
        return jsonify({"status": "success", "message": f"User '{full_name}' registered with iris scan."}), 201
    except Exception as error:
        return jsonify({"status": "error", "message": f"Database error: {str(error)}"}), 500
    finally:
        if conn is not None: conn.close()

@app.route('/identify', methods=['POST'])
def identify_iris():
    # ... (code for getting the image is the same)
    if 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image file provided."}), 400
    image_to_check = request.files['image']
    temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], str(uuid.uuid4()))
    try:
        image_to_check.save(temp_filepath)
        keypoints_unknown, descriptors_unknown = create_iris_template(temp_filepath)
        if descriptors_unknown is None or len(descriptors_unknown) < 80:
            return jsonify({"status": "success", "message": "Could not detect a clear iris."}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": f"Processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath): os.remove(temp_filepath)
    conn = None
    try:
        # ... (code for getting users from DB is the same)
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASS, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        cur.execute("SELECT id, full_name, iris_template FROM iris_users")
        all_iris_records = cur.fetchall()
        cur.close()
        if not all_iris_records:
             return jsonify({"status": "success", "message": "No users registered."}), 200
        
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        best_match = {"user_id": None, "full_name": None, "match_score": 0}
        for record in all_iris_records:
            user_id, full_name, template_data = record
            descriptors_known = pickle.loads(template_data)
            matches = bf.match(descriptors_unknown, descriptors_known)
            if len(matches) > best_match["match_score"]:
                best_match["match_score"] = len(matches)
                best_match["user_id"] = user_id
                best_match["full_name"] = full_name
        
        # --- THRESHOLD UPGRADED FOR HIGH ACCURACY ---
        MATCH_THRESHOLD = 500 

        if best_match["match_score"] > MATCH_THRESHOLD:
            return jsonify({ "status": "success", "message": f"Match found. Score: {best_match['match_score']}", "user": {"id": best_match["user_id"], "full_name": best_match["full_name"]} }), 200
        else:
            return jsonify({"status": "success", "message": f"No definitive match found. (Best score: {best_match['match_score']})"}), 200
    except Exception as error:
        return jsonify({"status": "error", "message": f"Database or matching error: {str(error)}"}), 500
    finally:
        if conn is not None: conn.close()

@app.route('/visualize_tool')
def visualize_tool_page():
    return render_template('iris_visualizer.html')

@app.route('/visualize_match', methods=['POST'])
def visualize_match():
    # ... (code for getting images is the same)
    if 'image_known' not in request.files or 'image_unknown' not in request.files:
        return jsonify({"status": "error", "message": "Missing one or both image files."}), 400
    image_known_file, image_unknown_file = request.files['image_known'], request.files['image_unknown']
    known_filepath = os.path.join(app.config['UPLOAD_FOLDER'], str(uuid.uuid4()))
    unknown_filepath = os.path.join(app.config['UPLOAD_FOLDER'], str(uuid.uuid4()))
    output_filepath = os.path.join(app.config['UPLOAD_FOLDER'], str(uuid.uuid4()) + ".jpg")
    try:
        image_known_file.save(known_filepath)
        image_unknown_file.save(unknown_filepath)
        kp_known, des_known = create_iris_template(known_filepath)
        kp_unknown, des_unknown = create_iris_template(unknown_filepath)
        if des_known is None or des_unknown is None:
            return jsonify({"status": "error", "message": "Could not find a clear iris in one or both images."}), 400
        
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des_known, des_unknown), key=lambda x: x.distance)
        img_known = cv2.imread(known_filepath); img_unknown = cv2.imread(unknown_filepath)
        match_visualization = cv2.drawMatches(img_known, kp_known, img_unknown, kp_unknown, matches[:50], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        
        score = len(matches)
        # --- THRESHOLD UPGRADED FOR CONSISTENCY AND HIGH ACCURACY ---
        MATCH_THRESHOLD = 500
        is_match = score > MATCH_THRESHOLD
        
        text = f"Match Score: {score}"; result_text = f"Result: {'MATCH' if is_match else 'NO MATCH'}"
        color = (0, 255, 0) if is_match else (0, 0, 255)
        cv2.putText(match_visualization, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(match_visualization, result_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
        cv2.imwrite(output_filepath, match_visualization)
        return send_file(output_filepath, mimetype='image/jpeg', as_attachment=False)
    except Exception as e:
        return jsonify({"status": "error", "message": f"An error occurred: {str(e)}"}), 500
    finally:
        if os.path.exists(known_filepath): os.remove(known_filepath)
        if os.path.exists(unknown_filepath): os.remove(unknown_filepath)
        if os.path.exists(output_filepath):
             try: os.remove(output_filepath)
             except Exception as e: print(f"Error removing output file: {e}")

# -----------------------------------------------------------------------------
# --- Main Execution Block ---
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    app.run(port=5003, debug=True)