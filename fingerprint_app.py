# -----------------------------------------------------------------------------
# Fingerprint Biometric System - Backend
# -----------------------------------------------------------------------------

# --- Core Flask and Utility Imports ---
import os
import uuid
import json
import pickle  # We use pickle to serialize/deserialize the OpenCV descriptors
from flask import Flask, request, jsonify, render_template

# --- Image Processing and Biometric Library ---
import cv2  # This is the OpenCV library
import numpy as np
import psycopg2 
# -----------------------------------------------------------------------------
# --- Application Setup and Configuration ---
# -----------------------------------------------------------------------------

app = Flask(__name__)
app.secret_key = 'a_secure_random_secret_for_fingerprints'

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
# --- Core Biometric Logic (using OpenCV) ---
# -----------------------------------------------------------------------------

# Initialize the ORB detector. This is our "feature extractor".
orb = cv2.ORB_create(nfeatures=1000) # We'll look for up to 1000 key points

def create_fingerprint_template(image_path):
    """
    Reads a fingerprint image and generates a template.
    The template consists of key points and their descriptors.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    
    # Detect key points and compute descriptors
    keypoints, descriptors = orb.detectAndCompute(img, None)
    
    return keypoints, descriptors

# -----------------------------------------------------------------------------
# --- Frontend Route ---
# -----------------------------------------------------------------------------

@app.route('/')
def home():
    """Serves the fingerprint system's main HTML page."""
    # We will create this 'fingerprint.html' file in the next step
    return render_template('fingerprint.html')

# -----------------------------------------------------------------------------
# --- API Endpoint: Fingerprint Registration ---
# -----------------------------------------------------------------------------

@app.route('/register', methods=['POST'])
def register_fingerprint():
    if 'image' not in request.files or 'full_name' not in request.form:
        return jsonify({"status": "error", "message": "Missing form data."}), 400
        
    image_file = request.files['image']
    full_name = request.form['full_name']
    
    filename = str(uuid.uuid4()) + os.path.splitext(image_file.filename)[1]
    temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    try:
        image_file.save(temp_filepath)
        
        # --- OpenCV Logic for Registration ---
        keypoints, descriptors = create_fingerprint_template(temp_filepath)
        
        if descriptors is None:
            return jsonify({"status": "error", "message": "Could not read image or find features."}), 400

        # We need to serialize the descriptors to store them in the database.
        # Pickle is a standard Python way to do this. We'll store it as bytes.
        template_data = pickle.dumps(descriptors)

    except Exception as e:
        return jsonify({"status": "error", "message": f"Processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)

    # --- Database Logic ---
    conn = None
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASS, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        
        # Note: We are inserting into 'fingerprint_users' and using psycopg2's binary adapter
        insert_script = "INSERT INTO fingerprint_users (full_name, fingerprint_template) VALUES (%s, %s)"
        # We must wrap our pickled data in psycopg2.Binary to store it correctly as bytea
        insert_values = (full_name, psycopg2.Binary(template_data))
        
        cur.execute(insert_script, insert_values)
        conn.commit()
        cur.close()
        return jsonify({"status": "success", "message": f"User '{full_name}' registered with fingerprint."}), 201
    except Exception as error:
        return jsonify({"status": "error", "message": f"Database error: {str(error)}"}), 500
    finally:
        if conn is not None:
            conn.close()

# -----------------------------------------------------------------------------
# --- API Endpoint: Fingerprint Identification ---
# -----------------------------------------------------------------------------

@app.route('/identify', methods=['POST'])
def identify_fingerprint():
    if 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image file provided."}), 400
    
    image_to_check = request.files['image']
    
    filename = str(uuid.uuid4()) + os.path.splitext(image_to_check.filename)[1]
    temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        image_to_check.save(temp_filepath)
        
        # --- OpenCV Logic for Identification ---
        keypoints_unknown, descriptors_unknown = create_fingerprint_template(temp_filepath)

        if descriptors_unknown is None:
            return jsonify({"status": "success", "message": "No features found in provided image."}), 200

    except Exception as e:
        return jsonify({"status": "error", "message": f"Processing error: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)

    # --- Database and Matching Logic ---
    conn = None
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASS, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        
        cur.execute("SELECT id, full_name, fingerprint_template FROM fingerprint_users")
        all_fingerprints = cur.fetchall()
        cur.close()

        if not all_fingerprints:
             return jsonify({"status": "success", "message": "No users registered in the system."}), 200

        # --- The Matching Process ---
        # Create a Brute-Force Matcher
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        best_match = {"user_id": None, "full_name": None, "match_score": 0}

        for fp_record in all_fingerprints:
            user_id, full_name, template_data = fp_record
            
            # Deserialize the template from the database
            descriptors_known = pickle.loads(template_data)
            
            # Match the descriptors
            matches = bf.match(descriptors_unknown, descriptors_known)
            
            # Keep the score of the best match found so far
            if len(matches) > best_match["match_score"]:
                best_match["match_score"] = len(matches)
                best_match["user_id"] = user_id
                best_match["full_name"] = full_name

        # --- Determine if the best match is good enough ---
        # This threshold is a critical value you might need to adjust.
        # A higher number means the match needs to be more certain.
        MATCH_THRESHOLD = 500 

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
    # Run this server on port 5002
    app.run(port=5002, debug=True)
