// Main application JavaScript
class AttendanceApp {
    constructor() {
        this.camera = null;
        this.stream = null;
        this.isProcessing = false;
    }

    // Initialize the application
    init() {
        this.setupEventListeners();
        this.checkPermissions();
    }

    // Setup event listeners
    setupEventListeners() {
        // Handle page visibility changes
        document.addEventListener('visibilitychange', () => {
            if (document.hidden && this.stream) {
                this.stopCamera();
            }
        });

        // Handle window resize
        window.addEventListener('resize', this.handleResize.bind(this));
    }

    // Check for required permissions
    async checkPermissions() {
        try {
            const permissions = await navigator.permissions.query({ name: 'camera' });
            console.log('Camera permission:', permissions.state);
        } catch (error) {
            console.log('Permission API not supported');
        }
    }

    // Start camera with error handling
    async startCamera(videoElement, options = {}) {
        try {
            if (this.stream) {
                this.stopCamera();
            }

            const constraints = {
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: 'user',
                    ...options
                }
            };

            this.stream = await navigator.mediaDevices.getUserMedia(constraints);
            
            if (videoElement) {
                videoElement.srcObject = this.stream;
                videoElement.onloadedmetadata = () => {
                    videoElement.play();
                };
            }

            return true;
        } catch (error) {
            console.error('Camera error:', error);
            this.showError('Camera access denied. Please allow camera access and try again.');
            return false;
        }
    }

    // Stop camera
    stopCamera() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
        }
    }

    // Capture image from video
    captureImage(videoElement, canvasElement) {
        if (!videoElement || !canvasElement) {
            throw new Error('Video or canvas element not found');
        }

        const context = canvasElement.getContext('2d');
        canvasElement.width = videoElement.videoWidth;
        canvasElement.height = videoElement.videoHeight;
        context.drawImage(videoElement, 0, 0);

        return canvasElement.toDataURL('image/jpeg', 0.8);
    }

    // Handle window resize
    handleResize() {
        // Adjust video elements if needed
        const videos = document.querySelectorAll('video');
        videos.forEach(video => {
            if (video.srcObject) {
                // Refresh video dimensions
                video.style.width = '100%';
                video.style.height = 'auto';
            }
        });
    }

    // Show success message
    showSuccess(message) {
        this.showAlert(message, 'success');
    }

    // Show error message
    showError(message) {
        this.showAlert(message, 'danger');
    }

    // Show warning message
    showWarning(message) {
        this.showAlert(message, 'warning');
    }

    // Show alert
    showAlert(message, type = 'info') {
        const alertContainer = document.getElementById('alertContainer') || document.querySelector('.container-fluid');
        
        const alertDiv = document.createElement('div');
        alertDiv.className = `alert alert-${type} alert-dismissible fade show`;
        alertDiv.innerHTML = `
            <i class="fas fa-${this.getIconForType(type)} me-2"></i>
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        `;

        alertContainer.insertBefore(alertDiv, alertContainer.firstChild);

        // Auto-dismiss after 5 seconds
        setTimeout(() => {
            if (alertDiv.parentNode) {
                alertDiv.remove();
            }
        }, 5000);
    }

    // Get icon for alert type
    getIconForType(type) {
        const icons = {
            'success': 'check-circle',
            'danger': 'exclamation-triangle',
            'warning': 'exclamation-circle',
            'info': 'info-circle'
        };
        return icons[type] || 'info-circle';
    }

    // Show loading state
    showLoading(element, show = true) {
        if (!element) return;

        if (show) {
            element.disabled = true;
            element.dataset.originalText = element.innerHTML;
            element.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Processing...';
        } else {
            element.disabled = false;
            element.innerHTML = element.dataset.originalText || element.innerHTML;
        }
    }

    // Get network information
    async getNetworkInfo() {
        try {
            const response = await fetch('https://api.ipify.org?format=json');
            const data = await response.json();
            return {
                ip: data.ip,
                timestamp: new Date().toISOString(),
                userAgent: navigator.userAgent
            };
        } catch (error) {
            console.error('Network info error:', error);
            return {
                ip: 'unknown',
                timestamp: new Date().toISOString(),
                userAgent: navigator.userAgent
            };
        }
    }

    // Validate email
    isValidEmail(email) {
        const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
        return emailRegex.test(email);
    }

    // Validate student ID
    isValidStudentId(studentId) {
        // Customize based on your student ID format
        const studentIdRegex = /^[A-Z]{2,3}\d{3,6}$/;
        return studentIdRegex.test(studentId);
    }

    // Format timestamp
    formatTimestamp(timestamp) {
        const date = new Date(timestamp);
        return date.toLocaleString();
    }

    //
