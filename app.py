import cv2
import numpy as np
import io
import math
from flask import Flask, request, send_file, jsonify
from flask_cors import CORS

# Initialize the Flask app
app = Flask(__name__)
# Enable CORS (Cross-Origin Resource Sharing) to allow our HTML page
# to send requests to this server
CORS(app)

def rotate_image(image, angle_degrees):
    """
    Rotates an image by a given angle, filling the new borders with white.
    """
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(255, 255, 255))
    return rotated

def correct_skew(image_stream):
    """
    Finds the skew angle of a document from an image stream and corrects it.
    
    Args:
        image_stream: A file-like object (e.g., from an upload).

    Returns:
        A numpy array of the corrected image, or None if correction fails.
    """
    try:
        # Read the image stream into a numpy array
        file_bytes = np.asarray(bytearray(image_stream.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            print("Error: Could not decode image.")
            return None

        print("Starting skew correction...")

        # 1. Preprocessing
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_not(gray)

        # 2. Edge Detection
        edges = cv2.Canny(gray, 50, 200, apertureSize=3)

        # 3. Line Detection
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                                minLineLength=50, maxLineGap=10)

        if lines is None:
            print("No lines detected. Returning original image.")
            return image

        print(f"Detected {len(lines)} line segments.")

        # 4. Angle Calculation
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if abs(angle) < 45:
                angles.append(angle)

        if not angles:
            print("No suitable text lines found. Returning original image.")
            return image

        # 5. Find the Dominant Angle
        median_angle = np.median(angles)
        print(f"Calculated skew angle: {median_angle:.2f} degrees")

        # 6. Rotation
        corrected_image = rotate_image(image, median_angle)
        print("Skew correction complete.")
        return corrected_image

    except Exception as e:
        print(f"An error occurred during skew correction: {e}")
        return None

# Define the API endpoint
@app.route('/correct-skew', methods=['POST'])
def handle_skew_correction():
    """
    Handle the image upload, correct it, and send it back.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if file:
        # Process the image
        corrected_image = correct_skew(file.stream)
        
        if corrected_image is None:
            return jsonify({"error": "Could not process image"}), 500

        # Encode the corrected image back to JPEG format in memory
        is_success, buffer = cv2.imencode(".jpg", corrected_image)
        if not is_success:
            return jsonify({"error": "Could not encode corrected image"}), 500
        
        # Create an in-memory file-like object
        img_io = io.BytesIO(buffer)
        
        # Send the image back as a file
        return send_file(
            img_io,
            mimetype='image/jpeg',
            as_attachment=True,
            download_name='corrected.jpg'
        )

# Run the app
if __name__ == '__main__':
    # Runs the server on http://127.0.0.1:5000
    app.run(debug=True, port=5000)
