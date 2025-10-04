# This is the main server that will act as the central hub for our application.

from flask import Flask, render_template

# Create the Flask application instance
app = Flask(__name__)

@app.route('/')
def home():
    """
    This function runs when a user visits the main URL.
    It serves the main homepage.
    """
    return render_template('home.html')

if __name__ == '__main__':
    # We will run this main server on the default port 5000.
    # Note: debug=False is better for a "main" page, but True is fine for now.
    app.run(port=5000, debug=True)