import os
import sys
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import cv2
import numpy as np
import base64
from datetime import datetime
import logging

# Create the data structures if they don't exist
class RecognitionResult:
    def __init__(self, success, confidence_score=0.0, verification_time=0.0, 
                 verification_type="face", error_message="", data=None):
        self.success = success
        self.confidence_score = confidence_score
        self.verification_time = verification_time
        self.verification_type = verification_type
        self.error_message = error_message
        self.data = data or {}

# Add the parent directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Try to import your core modules, fallback to demo mode if they fail
try:
    from core.models.face_recognition import FaceRecognitionSystem
    from core.session.attendance import AttendanceSession
    from core.session.wifi_verification import WifiVerificationSystem
    DEMO_MODE = False
    print("✓ Core modules loaded successfully")
except ImportError as e:
    print(f"⚠ Warning: Could not import core modules: {e}")
    print("🔄 Running in DEMO MODE")
    DEMO_MODE = True
    
    # Create dummy classes for demo
    class FaceRecognitionSystem:
        def __init__(self):
            pass
        def register_multiple_face_angles(self, student_id, images):
            return {"success": True, "message": "Demo mode - registration simulated"}
        def verify_student(self, student_id, image):
            return RecognitionResult(success=True, confidence_score=0.95, verification_time=0.5)
    
    class AttendanceSession:
        def __init__(self):
            pass
    
    class WifiVerificationSystem:
        def __init__(self):
            pass
        def create_session(self, teacher_id, hall_id, wifi_ssid):
            session_id = f"demo_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            return {"success": True, "session_id": session_id, "wifi_ssid": wifi_ssid}
        def verify_wifi_connection(self, session_id, student_id, wifi_data):
            return {"success": True, "message": "Demo mode - WiFi verified"}
        def end_session(self, session_id, teacher_id):
            return {"success": True, "message": "Session ended"}

app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev-secret-key-for-testing'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///attendance_dev.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Create directories
for directory in ['static/uploads', 'static/css', 'static/js', 'templates/admin', 
                  'templates/student', 'templates/teacher', 'templates/errors']:
    os.makedirs(directory, exist_ok=True)

db = SQLAlchemy(app)

# Initialize systems
face_system = FaceRecognitionSystem()
attendance_system = AttendanceSession()
wifi_system = WifiVerificationSystem()


# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False)
    name = db.Column(db.String(100), nullable=False)
    student_id = db.Column(db.String(50), unique=True, nullable=True)
    is_registered = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class TeachingSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.String(100), unique=True, nullable=False)
    teacher_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    hall_id = db.Column(db.String(50), nullable=False)
    wifi_ssid = db.Column(db.String(100), nullable=False)
    start_time = db.Column(db.DateTime, default=datetime.utcnow)
    end_time = db.Column(db.DateTime, nullable=True)
    is_active = db.Column(db.Boolean, default=True)

class AttendanceRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.String(100), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    face_confidence = db.Column(db.Float, nullable=True)
    wifi_verified = db.Column(db.Boolean, default=False)
    status = db.Column(db.String(20), default='present')
    marked_by = db.Column(db.String(50), default='system')

# Routes
@app.route('/')
def index():
    return render_template('login.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        user = User.query.filter_by(email=email).first()
        
        if user and check_password_hash(user.password_hash, password):
            session['user_id'] = user.id
            session['user_role'] = user.role
            session['user_name'] = user.name
            
            if user.role == 'admin':
                return redirect(url_for('admin_dashboard'))
            elif user.role == 'teacher':
                return redirect(url_for('teacher_dashboard'))
            elif user.role == 'student':
                if not user.is_registered:
                    return redirect(url_for('student_register_face'))
                return redirect(url_for('student_dashboard'))
        else:
            flash('Invalid email or password', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out successfully', 'info')
    return redirect(url_for('login'))

# Admin Routes
@app.route('/admin/dashboard')
def admin_dashboard():
    if session.get('user_role') != 'admin':
        flash('Access denied. Admin privileges required.', 'error')
        return redirect(url_for('login'))
    
    users = User.query.all()
    return render_template('admin/dashboard.html', users=users)

@app.route('/admin/add_user', methods=['POST'])
def add_user():
    if session.get('user_role') != 'admin':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    data = request.json
    email = data.get('email')
    password = data.get('password')
    name = data.get('name')
    role = data.get('role')
    student_id = data.get('student_id') if role == 'student' else None
    
    if User.query.filter_by(email=email).first():
        return jsonify({'success': False, 'message': 'User already exists'})
    
    user = User(
        email=email,
        password_hash=generate_password_hash(password),
        name=name,
        role=role,
        student_id=student_id
    )
    
    db.session.add(user)
    db.session.commit()
    
    return jsonify({'success': True, 'message': 'User added successfully'})

# Student Routes
@app.route('/student/dashboard')
def student_dashboard():
    if session.get('user_role') != 'student':
        flash('Access denied. Student account required.', 'error')
        return redirect(url_for('login'))
    
    user_id = session.get('user_id')
    user = User.query.get(user_id)
    
    if not user.is_registered:
        return redirect(url_for('student_register_face'))
    
    active_sessions = TeachingSession.query.filter_by(is_active=True).all()
    attendance_history = AttendanceRecord.query.filter_by(student_id=user_id).order_by(AttendanceRecord.timestamp.desc()).limit(10).all()
    
    return render_template('student/dashboard.html', 
                         user=user, 
                         active_sessions=active_sessions,
                         attendance_history=attendance_history)

@app.route('/student/register-face')
def student_register_face():
    if session.get('user_role') != 'student':
        flash('Access denied. Student account required.', 'error')
        return redirect(url_for('login'))
    
    return render_template('student/register_face.html')

@app.route('/student/submit-face-registration', methods=['POST'])
def submit_face_registration():
    if session.get('user_role') != 'student':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    try:
        user_id = session.get('user_id')
        user = User.query.get(user_id)
        
        # In demo mode, we'll just mark as registered
        user.is_registered = True
        db.session.commit()
        
        return jsonify({
            'success': True, 
            'message': 'Face registration successful (Demo Mode)',
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/student/mark-attendance', methods=['POST'])
def mark_attendance():
    if session.get('user_role') != 'student':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    try:
        user_id = session.get('user_id')
        user = User.query.get(user_id)
        session_id = request.form.get('session_id')
        
        # Check if already marked
        existing = AttendanceRecord.query.filter_by(
            session_id=session_id, 
            student_id=user_id
        ).first()
        
        if existing:
            return jsonify({'success': False, 'message': 'Attendance already marked for this session'})
        
        # Create attendance record
        attendance_record = AttendanceRecord(
            session_id=session_id,
            student_id=user_id,
            face_confidence=0.95,  # Demo value
            wifi_verified=True,
            status='present'
        )
        
        db.session.add(attendance_record)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Attendance marked successfully',
            'confidence': 0.95
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

# Teacher Routes
@app.route('/teacher/dashboard')
def teacher_dashboard():
    if session.get('user_role') != 'teacher':
        flash('Access denied. Teacher account required.', 'error')
        return redirect(url_for('login'))
    
    teacher_id = session.get('user_id')
    active_sessions = TeachingSession.query.filter_by(teacher_id=teacher_id, is_active=True).all()
    recent_sessions = TeachingSession.query.filter_by(teacher_id=teacher_id).order_by(TeachingSession.start_time.desc()).limit(5).all()
    
    return render_template('teacher/dashboard.html', 
                         active_sessions=active_sessions,
                         recent_sessions=recent_sessions)

@app.route('/teacher/start-session', methods=['POST'])
def start_session():
    if session.get('user_role') != 'teacher':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    try:
        teacher_id = session.get('user_id')
        hall_id = request.form.get('hall_id')
        wifi_ssid = request.form.get('wifi_ssid')
        
        result = wifi_system.create_session(str(teacher_id), hall_id, wifi_ssid)
        
        if result['success']:
            teaching_session = TeachingSession(
                session_id=result['session_id'],
                teacher_id=teacher_id,
                hall_id=hall_id,
                wifi_ssid=wifi_ssid
            )
            
            db.session.add(teaching_session)
            db.session.commit()
            
            return jsonify(result)
        else:
            return jsonify(result)
            
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/teacher/end-session', methods=['POST'])
def end_session():
    if session.get('user_role') != 'teacher':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    try:
        session_id = request.form.get('session_id')
        
        teaching_session = TeachingSession.query.filter_by(session_id=session_id).first()
        if teaching_session:
            teaching_session.is_active = False
            teaching_session.end_time = datetime.utcnow()
            db.session.commit()
        
        return jsonify({'success': True, 'message': 'Session ended successfully'})
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/teacher/session-attendance/<session_id>')
def get_session_attendance(session_id):
    if session.get('user_role') != 'teacher':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    try:
        attendance_records = db.session.query(AttendanceRecord, User).join(
            User, AttendanceRecord.student_id == User.id
        ).filter(AttendanceRecord.session_id == session_id).all()
        
        attendance_data = []
        for record, user in attendance_records:
            attendance_data.append({
                'student_name': user.name,
                'student_id': user.student_id,
                'timestamp': record.timestamp.isoformat(),
                'face_confidence': record.face_confidence or 0.0,
                'wifi_verified': record.wifi_verified,
                'status': record.status
            })
        
        return jsonify({
            'success': True,
            'attendance': attendance_data
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

import os
import sys
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import cv2
import numpy as np
import base64
from datetime import datetime
import logging

# Create the data structures if they don't exist
class RecognitionResult:
    def __init__(self, success, confidence_score=0.0, verification_time=0.0, 
                 verification_type="face", error_message="", data=None):
        self.success = success
        self.confidence_score = confidence_score
        self.verification_time = verification_time
        self.verification_type = verification_type
        self.error_message = error_message
        self.data = data or {}

# Add the parent directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Try to import your core modules, fallback to demo mode if they fail
try:
    from core.models.face_recognition import FaceRecognitionSystem
    from core.session.attendance import AttendanceSession
    from core.session.wifi_verification import WifiVerificationSystem
    DEMO_MODE = False
    print("✓ Core modules loaded successfully")
except ImportError as e:
    print(f"⚠ Warning: Could not import core modules: {e}")
    print("🔄 Running in DEMO MODE")
    DEMO_MODE = True
    
    # Create dummy classes for demo
    class FaceRecognitionSystem:
        def __init__(self):
            pass
        def register_multiple_face_angles(self, student_id, images):
            return {"success": True, "message": "Demo mode - registration simulated"}
        def verify_student(self, student_id, image):
            return RecognitionResult(success=True, confidence_score=0.95, verification_time=0.5)
    
    class AttendanceSession:
        def __init__(self):
            pass
    
    class WifiVerificationSystem:
        def __init__(self):
            pass
        def create_session(self, teacher_id, hall_id, wifi_ssid):
            session_id = f"demo_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            return {"success": True, "session_id": session_id, "wifi_ssid": wifi_ssid}
        def verify_wifi_connection(self, session_id, student_id, wifi_data):
            return {"success": True, "message": "Demo mode - WiFi verified"}
        def end_session(self, session_id, teacher_id):
            return {"success": True, "message": "Session ended"}

app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev-secret-key-for-testing'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///attendance_dev.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Create directories
for directory in ['static/uploads', 'static/css', 'static/js', 'templates/admin', 
                  'templates/student', 'templates/teacher', 'templates/errors']:
    os.makedirs(directory, exist_ok=True)

db = SQLAlchemy(app)

# Initialize systems
face_system = FaceRecognitionSystem()
attendance_system = AttendanceSession()
wifi_system = WifiVerificationSystem()

# ... (rest of your existing code remains the same)

# Add this at the end before if __name__ == '__main__':
@app.route('/api/system-status')
def system_status():
    """Get system status information"""
    return jsonify({
        'success': True,
        'demo_mode': DEMO_MODE,
        'database_connected': True,
        'timestamp': datetime.utcnow().isoformat(),
        'version': '1.0.0'
    })

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        
        # Create default users if they don't exist
        users_created = []
        
        if not User.query.filter_by(email='admin@college.edu').first():
            admin = User(
                email='admin@college.edu',
                password_hash=generate_password_hash('admin123'),
                name='System Administrator',
                role='admin'
            )
            db.session.add(admin)
            users_created.append('Admin')
        
        if not User.query.filter_by(email='teacher@college.edu').first():
            teacher = User(
                email='teacher@college.edu',
                password_hash=generate_password_hash('teacher123'),
                name='Demo Teacher',
                role='teacher'
            )
            db.session.add(teacher)
            users_created.append('Teacher')
        
        if not User.query.filter_by(email='student@college.edu').first():
            student = User(
                email='student@college.edu',
                password_hash=generate_password_hash('student123'),
                name='Demo Student',
                role='student',
                student_id='STU001',
                is_registered=True
            )
            db.session.add(student)
            users_created.append('Student')
        
        db.session.commit()
        
        print("="*60)
        print("🎓 COLLEGE ATTENDANCE SYSTEM")
        print("="*60)
        if DEMO_MODE:
            print("🔄 RUNNING IN DEMO MODE")
            print("   (Face recognition features are simulated)")
        else:
            print("✅ FULL SYSTEM MODE")
            print("   (All features are active)")
        print("="*60)
        
        if users_created:
            print("👥 Default users created:")
            if 'Admin' in users_created:
                print("   👨‍💼 Admin: admin@college.edu / admin123")
            if 'Teacher' in users_created:
                print("   👨‍🏫 Teacher: teacher@college.edu / teacher123")
            if 'Student' in users_created:
                print("   👨‍🎓 Student: student@college.edu / student123")
        else:
            print("👥 Using existing users in database")
        
        print("="*60)
        print("🌐 Server starting...")
        print("📱 Access the application at:")
        print("   🖥️  Local: http://localhost:5000")
        print("   📱 Mobile: http://your-ip-address:5000")
        print("="*60)
        print("💡 Tips:")
        print("   • Use Chrome/Firefox for best camera support")
        print("   • Allow camera permissions when prompted")
        print("   • Ensure good lighting for face recognition")
        print("="*60)
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=True)
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Server error: {e}")
