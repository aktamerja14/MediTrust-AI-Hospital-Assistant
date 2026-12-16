/**
 * MediTrust profile dialog (shared by the website, chat and admin pages).
 * Always loads the signed-in user's profile from the backend (GET /auth/me) and saves edits with PATCH /auth/me.
 * Needs auth.js loaded first.
 */
(function () {
  const isAdminPage = () => document.body.classList.contains('admin-page');
  const tokenKey = () => (isAdminPage() ? ADMIN_TOKEN_KEY : getValidTokenKey());
  const userKey = () => (tokenKey() === ADMIN_TOKEN_KEY ? ADMIN_USER_KEY : PATIENT_USER_KEY);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  let overlay;

  function build() {
    overlay = document.createElement('div');
    overlay.className = 'modal-overlay profile-overlay';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-labelledby', 'profileTitle');
    overlay.innerHTML = `
      <div class="modal-box">
        <button type="button" class="modal-close-btn" aria-label="Close profile">&times;</button>
        <div class="modal-header"><h3 id="profileTitle">My profile</h3></div>
        <div id="profileBody" aria-live="polite"></div>
      </div>`;
    document.body.appendChild(overlay);
    overlay.addEventListener('click', (e) => { if (e.target === overlay || e.target.closest('.modal-close-btn')) close(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
  }

  function close() {
    if (!overlay) return;
    overlay.classList.remove('active', 'show');
    overlay.setAttribute('aria-hidden', 'true');
    document.body.style.overflow = '';
    overlay._opener?.focus?.();
  }

  const body = () => overlay.querySelector('#profileBody');

  function renderState(html) { body().innerHTML = `<p class="profile-state" style="padding:1rem 0;text-align:center">${html}</p>`; }

  function renderProfile(user) {
    const joined = user.created_at ? new Date(user.created_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' }) : '—';
    body().innerHTML = `
      <form id="profileForm" novalidate>
        <div class="form-group" style="margin-bottom:1rem">
          <label for="profileName">Full name</label>
          <input class="form-control" id="profileName" maxlength="100" autocomplete="name" value="${esc(user.full_name)}" placeholder="Add your name">
        </div>
        <div class="form-group" style="margin-bottom:1rem">
          <label for="profileEmail">Email</label>
          <input class="form-control" id="profileEmail" value="${esc(user.email)}" readonly>
        </div>
        <dl style="display:grid;grid-template-columns:auto 1fr;gap:.4rem 1rem;margin:0 0 1.25rem;font-size:.9rem">
          <dt>Account type</dt><dd style="margin:0;text-transform:capitalize">${esc(user.role)}</dd>
          <dt>Member since</dt><dd style="margin:0">${esc(joined)}</dd>
          <dt>Status</dt><dd style="margin:0">${user.is_active ? 'Active' : 'Inactive'}</dd>
        </dl>
        <div id="profileMsg" role="status" style="min-height:1.25rem;margin-bottom:.5rem;font-size:.875rem"></div>
        <button type="submit" class="btn btn-primary btn-block" id="profileSave">Save changes</button>
      </form>`;
    const form = body().querySelector('#profileForm');
    const msg = form.querySelector('#profileMsg');
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const name = form.querySelector('#profileName').value.trim();
      const say = (t, color) => { msg.textContent = t; msg.style.color = color; };
      if (name.length < 2) return say('Please enter your name (at least 2 characters).', 'var(--emergency, #c0262d)');
      const btn = form.querySelector('#profileSave');
      btn.disabled = true; say('Saving…', 'inherit');
      try {
        const res = await fetch(`${API_BASE}/auth/me`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json', ...getAuthHeader(tokenKey()) },
          body: JSON.stringify({ full_name: name }),
        });
        if (res.status === 401) { Auth.logout(); return; }
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Could not save your changes.');
        localStorage.setItem(userKey(), JSON.stringify(data));
        document.dispatchEvent(new CustomEvent('profile:updated', { detail: data }));
        say('Saved.', 'var(--success, #15803d)');
      } catch (err) {
        say(err instanceof TypeError ? 'Cannot reach the server. Please try again.' : err.message, 'var(--emergency, #c0262d)');
      } finally {
        btn.disabled = false;
      }
    });
  }

  async function load() {
    renderState('Loading your profile…');
    try {
      const res = await fetch(`${API_BASE}/auth/me`, { headers: getAuthHeader(tokenKey()) });
      if (res.status === 401) { Auth.logout(); return; }
      if (!res.ok) throw new Error('bad status');
      const user = await res.json();
      localStorage.setItem(userKey(), JSON.stringify(user)); // refresh the cached copy
      renderProfile(user);
    } catch {
      renderState('We could not load your profile. <button type="button" class="btn btn-outline btn-sm" id="profileRetry">Try again</button>');
      body().querySelector('#profileRetry')?.addEventListener('click', load);
    }
  }

  function open() {
    if (!tokenKey() || !isAuthenticated(tokenKey())) { window.location.href = 'login.html'; return; }
    if (!overlay) build();
    overlay._opener = document.activeElement;
    overlay.setAttribute('aria-hidden', 'false');
    overlay.classList.add('active', 'show');
    document.body.style.overflow = 'hidden';
    load();
    setTimeout(() => overlay.querySelector('.modal-close-btn')?.focus(), 60);
  }

  // Menu items are created at different times on different pages, so listen on the document.
  document.addEventListener('click', (e) => {
    const trigger = e.target.closest('[data-open-profile]');
    if (!trigger) return;
    e.preventDefault();
    open();
  });

  // Keep the visible name in step after an edit.
  document.addEventListener('profile:updated', (e) => {
    const u = e.detail;
    const name = u.full_name || u.email || 'User';
    const initial = name.charAt(0).toUpperCase();
    document.querySelectorAll('#userName, .user-name, .dropdown-user-name, #dropdownUserName, #adminName, .admin-name').forEach((el) => { el.textContent = name; });
    document.querySelectorAll('.user-avatar, .dropdown-avatar, #userAvatar, #dropdownAvatar, #adminAvatar').forEach((el) => { el.textContent = initial; });
  });

  window.Profile = { open, close };
})();
