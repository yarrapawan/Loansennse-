/**
 * LoanSense Dark Mode Toggle
 * Persists theme preference in localStorage.
 * Swaps data-theme attribute on <html> element.
 */
(function () {
  const STORAGE_KEY = 'ls_theme';
  const html = document.documentElement;
  const icon = document.getElementById('themeIcon');

  // Apply saved theme immediately (before page paint)
  const savedTheme = localStorage.getItem(STORAGE_KEY) || 'light';
  html.setAttribute('data-theme', savedTheme);
  updateIcon(savedTheme);

  // Toggle on button click
  document.getElementById('themeToggle')?.addEventListener('click', () => {
    const current = html.getAttribute('data-theme');
    const next = current === 'dark' ? 'light' : 'dark';
    html.setAttribute('data-theme', next);
    localStorage.setItem(STORAGE_KEY, next);
    updateIcon(next);
  });

  function updateIcon(theme) {
    if (!icon) return;
    icon.className = theme === 'dark' ? 'bi bi-sun-fill' : 'bi bi-moon-fill';
  }
})();
