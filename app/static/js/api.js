/**
 * LoanSense API Client
 * Handles all fetch requests to the REST API.
 * Stores JWT token in localStorage.
 */

const LS_TOKEN_KEY = 'ls_token';

/**
 * Get stored JWT token.
 */
function getToken() {
  return localStorage.getItem(LS_TOKEN_KEY);
}

/**
 * Store JWT token.
 */
function setToken(token) {
  localStorage.setItem(LS_TOKEN_KEY, token);
}

/**
 * Remove JWT token (logout).
 */
function clearToken() {
  localStorage.removeItem(LS_TOKEN_KEY);
}

/**
 * Generic authenticated fetch wrapper.
 * @param {string} url - API endpoint
 * @param {object} options - fetch options
 * @returns {Promise<object>} - parsed JSON response
 */
async function apiFetch(url, options = {}) {
  const token = getToken();
  const headers = {
    'Content-Type': 'application/json',
    ...(token ? { 'Authorization': `Bearer ${token}` } : {}),
    ...(options.headers || {}),
  };

  const response = await fetch(url, { ...options, headers });
  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.error || `HTTP ${response.status}`);
  }
  return data;
}

/**
 * Login via API and store token.
 */
async function apiLogin(email, password) {
  const data = await apiFetch('/api/auth/login', {
    method: 'POST',
    body: JSON.stringify({ email, password }),
  });
  if (data.access_token) setToken(data.access_token);
  return data;
}

/**
 * Fetch prediction history for current user.
 */
async function apiGetHistory(page = 1) {
  return apiFetch(`/api/history?page=${page}`);
}

/**
 * Fetch all model metrics.
 */
async function apiGetMetrics() {
  return apiFetch('/api/metrics');
}

/**
 * Submit a prediction via API.
 */
async function apiPredict(formData) {
  return apiFetch('/api/predict', {
    method: 'POST',
    body: JSON.stringify(formData),
  });
}

/**
 * Show a toast notification.
 * @param {string} message
 * @param {'success'|'danger'|'warning'|'info'} type
 */
function showToast(message, type = 'info') {
  const container = document.getElementById('toastContainer') || createToastContainer();
  const id = `toast_${Date.now()}`;
  const icons = { success: 'check-circle-fill', danger: 'x-circle-fill', warning: 'exclamation-triangle-fill', info: 'info-circle-fill' };
  const toast = document.createElement('div');
  toast.className = `toast align-items-center text-white bg-${type} border-0`;
  toast.id = id;
  toast.setAttribute('role', 'alert');
  toast.innerHTML = `
    <div class="d-flex">
      <div class="toast-body">
        <i class="bi bi-${icons[type]} me-2"></i>${message}
      </div>
      <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
    </div>`;
  container.appendChild(toast);
  const bsToast = new bootstrap.Toast(toast, { delay: 4000 });
  bsToast.show();
  toast.addEventListener('hidden.bs.toast', () => toast.remove());
}

function createToastContainer() {
  const div = document.createElement('div');
  div.id = 'toastContainer';
  div.className = 'toast-container position-fixed bottom-0 end-0 p-3';
  div.style.zIndex = '11000';
  document.body.appendChild(div);
  return div;
}
