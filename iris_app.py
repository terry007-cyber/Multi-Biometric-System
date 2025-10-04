# -----------------------------------------------------------------------------
# Iris Biometric System - Backend
# -----------------------------------------------------------------------------

# --- Core Flask and Utility Imports ---
import os
import uuid
import json
import pickle
from flask import Flask, request, jsonify, render_template

# --- Image Processing and Biometric Library ---
import cv2
import numpy as np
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
DB_PASS = "admin" # <-- IMPORTANT! Make sure this is your actual password.
DB_HOST = "localhost"
DB_PORT = "5432"

# -----------------------------------------------------------------------------
# --- Core Biometric Logic (using OpenCV for Iris) ---
# -----------------------------------------------------------------------------

# Initialize the ORB detector, just like for fingerprints
orb = cv2.ORB_create(nfeatures=1500) # We can look for more features in an iris

def create_iris_template(image_path):
    """
    Reads an eye image, isolates the iris, and generates a template.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    
    # --- Step 1: Pre-processing to find the iris circle ---
    # Apply a blur to reduce noise and help the circle detector
    img = cv2.medianBlur(img, 5)
    
    # Use the Hough Circle Transform to find circles in the image
    # These parameters might need tuning for different image sources
    circles = cv2.HoughCircles(img, cv2.HOUGH_GRADIENT, 1, 120,
                               param1=100, param2=30,
                               minRadius=20, maxRadius=100)
    
    if circles is None:
        # If no circles are found, we can't proceed
        return None, None
        
    # --- Step 2: Isolate the Iris ---
    # Convert circle parameters to integers
    circles = np.uint16(np.around(circles))
    # Get the parameters of the first (and hopefully only) circle found
    i = circles[0, 0]
    x, y, r = i[0], i[1], i[2]
    
    # Create a circular mask to "cut out" the iris
    mask = np.zeros_like(img)
    cv2.circle(mask, (x, y), r, (255, 255, 255), thickness=-1)
    
    # Apply the mask to the original image to get just the iris region
    iris_only = cv2.bitwise_and(img, mask)

    # --- Step 3: Generate the Template from the Isolated Iris ---
    # Now that we have just the iris, we find its key features
    keypoints, descriptors = orb.detectAndCompute(iris_only, None)

    return keypoints, descriptors

# -----------------------------------------------------------------------------
# --- Frontend Route ---
# -----------------------------------------------------------------------------

@app.route('/')
def home():
    """Serves the iris system's main HTML page."""
    # We will create 'iris.html' in the next step
    return render_template('iris.html')

# -----------------------------------------------------------------------------
# --- API Endpoints (These are adapted from the fingerprint system) ---
# -----------------------------------------------------------------------------

@app.route('/register', methods=['POST'])
def register_iris():
    if 'image' not in request.files or 'full_name' not in request.form:
        return jsonify({"status": "error", "message": "Missing form data."}), 400
        
    image_file = request.files['image']
    full_name = request.form['full_name']
    
    filename = str(uuid.uuid4()) + os.path.splitext(image_file.filename)[1]
    temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    try:
        image_file.save(temp_filepath)
        keypoints, descriptors = create_iris_template(temp_filepath)
        
        if descriptors is None:
            return jsonify({"status": "error", "message": "Could not detect an iris in the provided image."}), 400

        template_data = pickle.dumps(descriptors)

    except Exception as e:
        return jsonify({"status": "error", "message": f"Processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)

    conn = None
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASS, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        
        insert_script = "INSERT INTO iris_users (full_name, iris_template) VALUES (%s, %s)"
        insert_values = (full_name, psycopg2.Binary(template_data))
        
        cur.execute(insert_script, insert_values)
        conn.commit()
        cur.close()
        return jsonify({"status": "success", "message": f"User '{full_name}' registered with iris scan."}), 201
    except Exception as error:
        return jsonify({"status": "error", "message": f"Database error: {str(error)}"}), 500
    finally:
        if conn is not None:
            conn.close()

@app.route('/identify', methods=['POST'])
def identify_iris():
    if 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image file provided."}), 400
    
    image_to_check = request.files['image']
    
    filename = str(uuid.uuid4()) + os.path.splitext(image_to_check.filename)[1]
    temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        image_to_check.save(temp_filepath)
        keypoints_unknown, descriptors_unknown = create_iris_template(temp_filepath)

        if descriptors_unknown is None:
            return jsonify({"status": "success", "message": "Could not detect an iris in the provided image."}), 200

    except Exception as e:
        return jsonify({"status": "error", "message": f"Processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)

    conn = None
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASS, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        
        cur.execute("SELECT id, full_name, iris_template FROM iris_users")
        all_iris_records = cur.fetchall()
        cur.close()

        if not all_iris_records:
             return jsonify({"status": "success", "message": "No users registered in the system."}), 200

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

        MATCH_THRESHOLD = 92 # A starting threshold for iris matching

        if best_match["match_score"] > MATCH_THRESHOLD:
            return jsonify({
                "status": "success",
                "message": f"Match found. Score: {best_match['match_score']}",
                "user": {"id": best_match["user_id"], "full_name": best_match["full_name"]}
            }), 200
        else:
            return jsonify({"status": "success", "message": f"No definitive match found. (Best score: {best_match['match_score']})"}), 200

    except Exception as error:
        return jsonify({"status": "error", "message": f"Database or matching error: {str(error)}"}), 500
    finally:
        if conn is not None:
            conn.close()

# -----------------------------------------------------------------------------
# --- Main Execution Block ---
# -----------------------------------------------------------------------------

if __name__ == '__main__':
    # Run this server on port 5003
    app.run(port=5003, debug=True)