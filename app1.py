"""
Face Recognition Attendance System (Flask)
------------------------------------------
* /api/employees/register - Register new employees
* /api/employees/link-face - Link face embeddings to employees
* /api/dataset/create - Save raw images to dataset/<name>/
* /api/enroll - Extract embeddings and store in embeddings.pkl
* /api/recognize - Recognize faces and mark attendance
* /api/attendance/report - Generate attendance reports
"""
import os
import cv2
import sqlite3
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle
import base64

from core.utils import decode_base64_image
from core.face_engine import get_faces
from core.embedding_db import (
    init_db as init_embed_db,
    add_embedding,
    match_embedding,
)

# Initialize Flask app
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

app = Flask(__name__)
CORS(app)

def init_db():
    """Initialize SQLite database with employees, face_embeddings and attendance tables"""
    conn = sqlite3.connect('attendance.db')
    cursor = conn.cursor()
    
    # Employees table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS employees (
        employee_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        domain TEXT NOT NULL,
        position TEXT,
        department TEXT,
        registered_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    # Face embeddings table (links employee IDs to embedding names)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS face_embeddings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        employee_id TEXT UNIQUE,
        embedding_name TEXT UNIQUE,
        FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
    )
    ''')
    
    # Attendance table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT NOT NULL,
            name TEXT NOT NULL,
            domain TEXT NOT NULL,
            date TEXT NOT NULL,
            checkin TEXT,
            checkout TEXT,
            status TEXT CHECK(status IN ('present', 'late', 'absent')),
            FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
        )
    ''')
    
    conn.commit()
    conn.close()

# Initialize databases
init_db()
init_embed_db()  # loads/creates embeddings.pkl

# Serve HTML interface
@app.route("/")
def serve_interface():
    return send_from_directory("static","final_test2.html")

# Employee Management Endpoints
@app.route('/api/employees/register', methods=['POST'])
def register_employee():
    """Register a new employee"""
    data = request.json
    required_fields = ['employee_id', 'name', 'domain']
    
    if not all(field in data for field in required_fields):
        return jsonify({"status": "error", "message": "Missing required fields"}), 400
    
    try:
        conn = sqlite3.connect('attendance.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO employees (employee_id, name, domain, position, department)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            data['employee_id'],
            data['name'],
            data['domain'],
            data.get('position', ''),
            data.get('department', '')
        ))
        
        conn.commit()
        return jsonify({
            "status": "success",
            "employee_id": data['employee_id']
        })
        
    except sqlite3.IntegrityError:
        return jsonify({
            "status": "error",
            "message": "Employee ID already exists"
        }), 400
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500
    finally:
        conn.close()

@app.route('/api/employees/link-face', methods=['POST'])
def link_face_to_employee():
    """Link a face embedding to an employee"""
    data = request.json
    required_fields = ['employee_id', 'embedding_name']
    
    if not all(field in data for field in required_fields):
        return jsonify({
            "status": "error",
            "message": "Missing required fields"
        }), 400
    
    try:
        conn = sqlite3.connect('attendance.db')
        cursor = conn.cursor()
        
        # Verify employee exists
        cursor.execute(
            'SELECT 1 FROM employees WHERE employee_id = ?',
            (data['employee_id'],))
        if not cursor.fetchone():
            return jsonify({
                "status": "error",
                "message": "Employee not found"
            }), 404
        
        # Create or update face embedding link
        cursor.execute('''
            INSERT OR REPLACE INTO face_embeddings (employee_id, embedding_name)
            VALUES (?, ?)
        ''', (data['employee_id'], data['embedding_name']))
        
        conn.commit()
        return jsonify({"status": "success"})
        
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500
    finally:
        conn.close()

@app.route('/api/employees', methods=['GET'])
def get_employees():
    try:
        conn = sqlite3.connect('attendance.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT e.employee_id, e.name, e.domain, e.position, e.department, e.registered_date, fe.embedding_name as face_embedding_id
            FROM employees e
            LEFT JOIN face_embeddings fe ON e.employee_id = fe.employee_id
        ''')
        
        employees = []
        for row in cursor.fetchall():
            employees.append({
                "employee_id": row[0],
                "name": row[1],
                "domain": row[2],
                "position": row[3],
                "department": row[4],
                "registered_date": row[5],
                "face_embedding_id": row[6]
            })
        
        conn.close()
        return jsonify(employees)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# Face Recognition Endpoints
@app.route("/api/dataset/create", methods=["POST"])
def dataset_create():
    """Save raw images to dataset directory"""
    data = request.get_json(force=True)
    name = data.get("name", "").strip()
    images = data.get("images", [])

    if not name or not images:
        return jsonify({
            "status": "error",
            "message": "Both 'name' and 'images' are required"
        }), 400

    person_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(person_dir, exist_ok=True)

    saved = skipped = 0
    for idx, img_b64 in enumerate(images):
        try:
            bgr = decode_base64_image(img_b64)
            save_path = os.path.join(person_dir, f"{name}_{idx+1}.jpg")
            cv2.imwrite(save_path, bgr)
            saved += 1
        except Exception:
            skipped += 1

    return jsonify({
        "status": "success" if saved > 0 else "partial",
        "name": name,
        "saved": saved,
        "skipped": skipped,
        "path": person_dir
    })

@app.route('/api/untrained-persons', methods=['GET'])
def get_untrained_persons():
    """Returns persons from ./dataset who are NOT present in embedding.pkl"""
    try:
        DATASET_PATH = './dataset'
        EMBEDDINGS_FILE = './embeddings.pkl'

        # Get all folder names from dataset directory
        try:
            all_persons = set(
                name for name in os.listdir(DATASET_PATH)
                if os.path.isdir(os.path.join(DATASET_PATH, name))
            )
        except FileNotFoundError:
            return jsonify({
                "status": "error",
                "message": "Dataset directory not found"
            }), 404

        # Load trained persons from embedding.pkl
        trained_persons = set()
        if os.path.exists(EMBEDDINGS_FILE):
            try:
                with open(EMBEDDINGS_FILE, 'rb') as f:
                    embeddings = pickle.load(f)
                    if isinstance(embeddings, dict):
                        trained_persons = set(embeddings.keys())
                    else:
                        return jsonify({
                            "status": "error",
                            "message": "Invalid format in embedding.pkl"
                        }), 500
            except Exception as e:
                return jsonify({
                    "status": "error",
                    "message": f"Error loading embeddings: {str(e)}"
                }), 500

        # Find untrained persons
        untrained_persons = sorted(all_persons - trained_persons)

        # Prepare result with thumbnails
        result = []
        for person in untrained_persons[:50]:
            person_dir = os.path.join(DATASET_PATH, person)
            images = []
            try:
                for file in os.listdir(person_dir):
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        with open(os.path.join(person_dir, file), 'rb') as f:
                            img_b64 = base64.b64encode(f.read()).decode('utf-8')
                            images.append(f"data:image/jpeg;base64,{img_b64}")
                        if len(images) >= 5:
                            break
                if images:
                    result.append({
                        "name": person,
                        "image_count": len(images),
                        "images": images
                    })
            except Exception as e:
                print(f"Failed to process images for {person}: {e}")
                continue

        return jsonify({
            "status": "success",
            "count": len(result),
            "untrained_persons": result
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Unexpected error: {str(e)}"
        }), 500

@app.route("/api/enroll", methods=["POST"])
def enroll():
    """Extract face embeddings and store them"""
    data = request.get_json(force=True)
    name = data.get("name", "").strip()
    images = data.get("images", [])

    if not name or not images:
        return jsonify({
            "status": "error",
            "message": "Both 'name' and 'images' are required"
        }), 400

    added = failed = 0
    for img_b64 in images:
        try:
            bgr = decode_base64_image(img_b64)
            faces = get_faces(bgr)  # [(emb, bbox), …]
            if not faces:
                failed += 1
                continue
            emb, _ = faces[0]  # first face only
            add_embedding(name, emb)
            added += 1
        except Exception:
            failed += 1

    status = "success" if added else "error"
    return jsonify({
        "status": status,
        "name": name,
        "added": added,
        "failed": failed,
        "total_images": len(images)
    }), (200 if added else 400)

@app.route("/api/recognize", methods=["POST"])
def recognize():
    """Recognize faces and mark attendance"""
    data = request.get_json(force=True)
    if not data:
        return jsonify({
            "status": "error",
            "message": "No JSON data received"
        }), 400

    img_b64 = data.get("image", "")
    if not img_b64:
        return jsonify({
            "status": "error",
            "message": "Missing 'image' field"
        }), 400

    threshold = float(data.get("threshold", 0.35))

    try:
        # Handle data URL if present
        if img_b64.startswith('data:image'):
            parts = img_b64.split(',')
            if len(parts) != 2:
                return jsonify({
                    "status": "error",
                    "message": "Invalid data URL format"
                }), 400
            img_b64 = parts[1]

        # Validate base64
        base64.b64decode(img_b64, validate=True)
        
        # Process image
        bgr = decode_base64_image(img_b64)
        results = []
        conn = sqlite3.connect('attendance.db')
        cursor = conn.cursor()

        current_time = datetime.now().strftime('%H:%M:%S')
        today_str = datetime.now().date().isoformat()

        for emb, bbox in get_faces(bgr):
            name, score = match_embedding(emb, threshold)
            
            if name != "unknown":
                cursor.execute('''
                    SELECT e.employee_id, e.name, e.domain, e.position, e.department 
                    FROM employees e
                    JOIN face_embeddings fe ON e.employee_id = fe.employee_id
                    WHERE fe.embedding_name = ?
                ''', (name,))
                
                employee = cursor.fetchone()
                if employee:
                    employee_id = employee[0]
                    employee_name = employee[1]
                    domain = employee[2]

                    cursor.execute("""
                        SELECT id, checkin, status FROM attendance
                        WHERE employee_id = ? AND date = ?
                    """, (employee_id, today_str))
                    
                    row = cursor.fetchone()
                    
                    if not row:
                        hour = int(current_time.split(':')[0])
                        status = 'present' if hour < 10 else 'late'
                        cursor.execute('''
                            INSERT INTO attendance 
                            (employee_id, name, domain, date, checkin, status)
                            VALUES (?, ?, ?, ?, ?, ?)
                        ''', (employee_id, employee_name, domain, today_str, current_time, status))
                        attendance_status = status
                    else:
                        cursor.execute('''
                            UPDATE attendance SET checkout = ?
                            WHERE id = ?
                        ''', (current_time, row[0]))
                        attendance_status = row[2]  # existing status
                    
                    conn.commit()
                    
                    results.append({
                        "type": "employee",
                        "employee_id": employee_id,
                        "name": employee_name,
                        "domain": domain,
                        "position": employee[3],
                        "department": employee[4],
                        "confidence": float(score),
                        "bbox": bbox,
                        "timestamp": datetime.now().isoformat(),
                        "status": attendance_status
                    })
            else:
                results.append({
                    "type": "unknown",
                    "confidence": float(score),
                    "bbox": bbox
                })
        
        conn.close()
        return jsonify({
            "status": "success",
            "recognitions": results
        })
        
    except ValueError as e:
        return jsonify({
            "status": "error",
            "message": f"Invalid image data: {str(e)}"
        }), 400
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Processing error: {str(e)}"
        }), 500

# Attendance Reporting
@app.route('/api/attendance/report', methods=['GET'])
def attendance_report():
    """Generate attendance reports"""
    date_from = request.args.get('from', datetime.now().strftime('%Y-%m-01'))
    date_to = request.args.get('to', datetime.now().strftime('%Y-%m-%d'))
    
    try:
        conn = sqlite3.connect('attendance.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT 
                a.employee_id, 
                e.name, 
                e.domain,
                e.department,
                COUNT(a.id) as days_present,
                SUM(CASE WHEN a.status = 'late' THEN 1 ELSE 0 END) as days_late
            FROM attendance a
            JOIN employees e ON a.employee_id = e.employee_id
            WHERE a.date BETWEEN ? AND ?
            GROUP BY a.employee_id
        ''', (date_from, date_to))
        
        report = []
        for row in cursor.fetchall():
            report.append({
                "employee_id": row[0],
                "name": row[1],
                "domain": row[2],
                "department": row[3],
                "days_present": row[4],
                "days_late": row[5]
            })
        
        conn.close()
        return jsonify({
            "status": "success",
            "report": report,
            "period": f"{date_from} to {date_to}"
        })
        
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route('/api/attendance/detail', methods=['GET'])
def attendance_detail():
    name = request.args.get('name')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    if not name:
        return jsonify({"status": "error", "message": "Name is required"}), 400
    
    try:
        conn = sqlite3.connect('attendance.db')
        cursor = conn.cursor()
        
        query = '''
            SELECT a.date, a.checkin, a.checkout, a.status
            FROM attendance a
            JOIN employees e ON a.employee_id = e.employee_id
            WHERE e.name = ?
        '''
        params = [name]
        
        if start_date:
            query += ' AND a.date >= ?'
            params.append(start_date)
            
        if end_date:
            query += ' AND a.date <= ?'
            params.append(end_date)
            
        query += ' ORDER BY a.date DESC'
        
        cursor.execute(query, params)
        
        records = []
        for row in cursor.fetchall():
            records.append({
                "date": row[0],
                "checkin": row[1],
                "checkout": row[2],
                "status": row[3]
            })
        
        conn.close()
        return jsonify({
            "status": "success",
            "records": records
        })
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/admin/stats', methods=['GET'])
def admin_stats():
    today = datetime.now().date().isoformat()
    
    try:
        conn = sqlite3.connect('attendance.db')
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM employees')
        total_employees = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT COUNT(DISTINCT employee_id) 
            FROM attendance 
            WHERE date = ? AND status = 'present'
        ''', (today,))
        present_today = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT COUNT(DISTINCT employee_id) 
            FROM attendance 
            WHERE date = ? AND status = 'late'
        ''', (today,))
        late_today = cursor.fetchone()[0]
        
        absent_today = total_employees - (present_today + late_today)
        
        conn.close()
        return jsonify({
            "total_employees": total_employees,
            "present_today": present_today,
            "late_today": late_today,
            "absent_today": absent_today
        })
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)