# Multi-Modal Biometric Identification System

## Overview

This is a comprehensive, full-stack web application that provides a platform for biometric registration and identification using three distinct modalities: **Face Recognition**, **Fingerprint Analysis**, and **Iris Scanning**.

The project is architected using a modular, microservices-style approach. Each biometric system operates as an independent service with its own backend and frontend, all accessible from a central, user-friendly homepage. This design makes the system scalable, maintainable, and easy to extend.

This project is intended as a robust foundation that can be professionally modified and extended for more advanced use cases.

---

## Features

- **Central Hub:** A main homepage for easy navigation between systems.
- **Face Recognition Module:** Registers and identifies users based on facial images, powered by a deep learning model.
- **Fingerprint Analysis Module:** Registers and identifies users based on fingerprint images, utilizing OpenCV's ORB algorithm.
- **Iris Scanning Module:** Registers and identifies users based on eye images, employing OpenCV's Hough Circle Transform and ORB algorithm.
- **Full-Stack Architecture:**
    - **Backend:** Python with the Flask web framework.
    - **Database:** PostgreSQL for robust, transactional data storage.
    - **Frontend:** A clean and responsive user interface built with HTML, CSS, and modern JavaScript (Fetch API).

---

## Getting Started: Setup and Installation

Follow these steps to set up and run the project on your local machine.

### 1. Prerequisites

- Python 3.8+
- PostgreSQL Server
- A Python virtual environment (highly recommended)

### 2. Database Setup (Critical Step)

1.  Ensure your PostgreSQL server is running.
2.  Using a tool like **pgAdmin**, create a new database. For this project, the required name is `biometric_system`.
3.  Connect to your new `biometric_system` database using the **Query Tool**.
4.  Execute the following SQL commands one by one to create the required tables before running the application.

    **Table 1: Face Recognition Users**
    ```sql
    CREATE TABLE users (
        id BIGSERIAL PRIMARY KEY,
        full_name TEXT NOT NULL,
        biometric_template TEXT NOT NULL,
        registered_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
    );
    ```

    **Table 2: Fingerprint Users**
    ```sql
    CREATE TABLE fingerprint_users (
        id BIGSERIAL PRIMARY KEY,
        full_name TEXT NOT NULL,
        fingerprint_template BYTEA NOT NULL,
        registered_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
    );
    ```

    **Table 3: Iris Users**
    ```sql
    CREATE TABLE iris_users (
        id BIGSERIAL PRIMARY KEY,
        full_name TEXT NOT NULL,
        iris_template BYTEA NOT NULL,
        registered_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
    );
    ```

### 3. Application Installation

1.  **Clone the repository** or download the project files.
2.  **Create and activate a Python virtual environment**:
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```
3.  **Install all required libraries** from the `requirements.txt` file:
    ```bash
    pip install -r requirements.txt
    ```
4.  **Configure Database Passwords:** Open `face_app.py`, `fingerprint_app.py`, and `iris_app.py` and update the `DB_PASS` variable to match your PostgreSQL superuser password.

---

## How to Run the Application

This application requires **four separate terminals** to run simultaneously.

1.  **Terminal 1 (Main Hub):** `python main_server.py` (Runs on `http://127.0.0.1:5000`)
2.  **Terminal 2 (Face System):** `python face_app.py` (Runs on `http://127.0.0.1:5001`)
3.  **Terminal 3 (Fingerprint System):** `python fingerprint_app.py` (Runs on `http://127.0.0.1:5002`)
4.  **Terminal 4 (Iris System):** `python iris_app.py` (Runs on `http://127.0.0.1:5003`)

### Accessing the Application

-   Open your web browser and navigate to the main hub URL: **`http://127.0.0.1:5000`**

---

## Technical Details: Biometric Algorithms

This system uses different, specialized algorithms for each biometric modality.

### 1. Face Recognition

- **Algorithm:** The `face_recognition` library is a high-level wrapper around the **dlib** library's state-of-the-art face recognition model, which is based on a **ResNet-34 deep learning network**.
- **Implementation:** The model processes a face image and outputs a **128-dimensional vector** (face encoding). Identification is performed by calculating the **Euclidean distance** between vectors to measure similarity.

### 2. Fingerprint & Iris Analysis

- **Algorithm:** For both modalities, we use the **ORB (Oriented FAST and Rotated BRIEF)** algorithm from OpenCV for high-speed feature detection.
- **Implementation:**
    - **Iris Pre-processing:** The **Hough Circle Transform** mathematically detects and isolates the circular iris region from the rest of the eye.
    - **Feature Extraction:** ORB scans the image (fingerprint or isolated iris) to find hundreds of unique **keypoints**.
    - **Template Generation:** For each keypoint, a **descriptor** vector is generated. The collection of all descriptors forms the biometric template.
    - **Matching:** A **Brute-Force Matcher** compares descriptors between two images and generates a quantitative **match score**. This score is checked against a tunable `MATCH_THRESHOLD` to determine if it's a positive identification.

---

## For Developers

### API Testing (via Postman)

The backend API endpoints can be tested directly using a tool like [Postman](https://www.postman.com/). This is useful for debugging the backend independently from the frontend.

**Example: Registering a Face**
- **URL:** `http://127.0.0.1:5001/register`
- **Method:** `POST`
- **Body:** `form-data`
  - `full_name` (Text): `Test User`
  - `image` (File): *[Select a face image file]*

A successful request will return a `201 Created` status and a confirmation JSON.

### Professional Extension and Modification

This project serves as a strong foundation. Here are ways a professional developer could extend it:

-   **Database Unification:** Refactor the three separate user tables into a more normalized relational model (e.g., a single `users` table and a `biometrics` table with a foreign key).
-   **Accuracy Calibration:** The `MATCH_THRESHOLD` values in the fingerprint and iris modules are critical. They should be carefully calibrated using a large test dataset to find the optimal balance between False Acceptance Rate (FAR) and False Rejection Rate (FRR).
-   **Iris Normalization:** Implement iris normalization (unwrapping the iris into a rectangular block) in `iris_app.py` for a significant boost in accuracy.
-   **Production Deployment:** Replace the Flask development servers with a production-grade WSGI server like Gunicorn or Waitress, likely sitting behind a reverse proxy like Nginx.
-   **Security Hardening:** Implement user authentication (e.g., JWT-based sessions) to secure the API endpoints and control access.

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
```
