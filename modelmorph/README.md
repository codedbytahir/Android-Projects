# ModelMorph 🧠

**ModelMorph** is a full-stack AI utility app that allows users to convert AI models into the `.task` file format compatible with the Google AI Edge Gallery. This enables developers and enthusiasts to run open-source models on Android devices using Google's LiteRT framework.

This MVP provides a clean, single-page web app to make model conversion fast, simple, and accessible.

---

## 🎯 Key Features (MVP)

*   **File Upload**: Upload model files directly (`.pt`, `.pb`, `.onnx`).
*   **Hugging Face Integration**: Convert models directly from a Hugging Face repository link.
*   **Simulated Conversion**: The backend simulates the conversion process, packaging the model into a `.task` file.
*   **Configurable Options**: Choose model type, quantization, and target device.
*   **Secure & Private**: No login required, and temporary files are automatically deleted after 30 minutes.

---

## 🧱 Tech Stack

*   **Frontend**: HTML, Tailwind CSS, Vanilla JavaScript
*   **Backend**: Python with FastAPI
*   **Hugging Face Integration**: `huggingface_hub`
*   **Web Servers**: `uvicorn` (backend), Python's built-in `http.server` (frontend)

---

## 🚀 Getting Started

### 1. Prerequisites

*   Python 3.8+
*   `pip` for package management

### 2. Clone the Repository

```bash
git clone <repository_url>
cd modelmorph
```

### 3. Install Dependencies

Install the required Python packages for the backend:

```bash
pip install -r requirements.txt
```

### 4. Run the Backend Server

The backend API is a FastAPI application. Run it from the project's root directory:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --app-dir modelmorph/backend
```
The API will be available at `http://localhost:8000`.

### 5. Run the Frontend Server

The frontend is a simple HTML/CSS/JS application. Serve it using Python's built-in HTTP server from the project's root directory:

```bash
cd modelmorph/frontend
python3 -m http.server 8080
```
The web app will be accessible at **http://localhost:8080**.

---

## 📝 How to Use

1.  **Open the Web App**: Navigate to `http://localhost:8080` in your web browser.
2.  **Choose Model Source**:
    *   **Upload File**: Click the "Upload File" tab, then drag and drop your model file or click to browse.
    *   **Hugging Face**: Click the "Hugging Face" tab and paste the repository ID (e.g., `google/mobilenet_v2_1.0_224`). You can also specify an optional filename.
3.  **Configure Options**: Select the model framework, desired quantization, and target device from the dropdown menus.
4.  **Convert**: Click the "Convert Model" button.
5.  **Download**: Once the conversion is complete, a download button will appear. Click it to save your `.task` file.

---

## 💡 Future Development

This MVP is the foundation for a more powerful tool. Future additions may include:
*   End-to-end ONNX support.
*   Auto-metadata generation using an LLM.
*   A model playground for testing inference.
*   User accounts for saving conversion history.

Enjoy using ModelMorph!
