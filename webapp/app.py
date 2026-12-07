from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
import base64
from datetime import datetime
import logging
from config import config

# Import your existing core modules
import sys
sys.path.append('../')
from core.models.face_recognition import FaceRecognitionSystem
from core.session.attendance import AttendanceSession
from core.session.wifi_verification import WifiVerificationSystem

def create_app(config_name='default'):
    app = Flask(__name__)
    app.config.from_object(config[config_name])
    
    # Create upload directory
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    return app

app = create_app(os.environ.get('FLASK_ENV', 'development'))
db = SQLAlchemy(app)

# Initialize your existing systems
face_system = FaceRecognitionSystem()
attendance_system = AttendanceSession()
wifi_system = WifiVerificationSystem()

# Database Models (same as before)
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

# Error Handlers
@app.errorhandler(404)
def not_found_error(error):
    return render_template('errors/404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    db.session.rollback()
    return render_template('errors/500.html'), 500

# Add all your previous routes here...
# (I'll include the key ones and additions)

# Enhanced network detection route
@app.route('/api/detect-network')
def detect_network():
    """Enhanced network detection for better WiFi verification"""
    try:
        client_ip = request.environ.get('HTTP_X_FORWARDED_FOR', 
                                      request.environ.get('REMOTE_ADDR', 'unknown'))
        
        # Extract network information
        network_info = {
            'ip': client_ip,
            'subnet': '.'.join(client_ip.split('.')[:3]) + '.0' if client_ip != 'unknown' else 'unknown',
            'user_agent': request.headers.get('User-Agent', ''),
            'timestamp': datetime.utcnow().isoformat(),
            'headers': dict(request.headers)
        }
        
        return jsonify({
            'success': True,
            'network_info': network_info
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        })

# Manual attendance editing for teachers
@app.route('/teacher/edit-attendance', methods=['POST'])
def edit_attendance():
    if session.get('user_role') != 'teacher':
        return jsonify({'success': False, 'message': 'Unauthorized'}), 403
    
    try:
        data = request.json
        record_id = data.get('record_id')
        new_status = data.get('status')
        
        record = AttendanceRecord.query.get(record_id)
        if not record:
            return jsonify({'success': False, 'message': 'Record not found'})
        
        record.status = new_status
        record.marked_by = 'teacher_manual'
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Attendance updated successfully'
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        
        # Create default admin user
        admin = User.query.filter_by(email='admin@college.edu').first()
        if not admin:
            admin = User(
                email='admin@college.edu',
                password_hash=generate_password_hash('admin123'),
                name='System Administrator',
                role='admin'
            )
            db.session.add(admin)
            db.session.commit()
            print("Default admin created: admin@college.edu / admin123")
    
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=app.config['DEBUG'])
