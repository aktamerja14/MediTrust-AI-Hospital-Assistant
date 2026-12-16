/**
 * MediTrust AI Health Assistant Chat Application
 * Pure Vanilla JavaScript (Zero external dependencies)
 * Backend-integrated version using FastAPI + MongoDB
 */

// API_BASE is defined in auth.js (loaded first)
const ChatApp = {
  currentConversationId: null,
  conversations: [],
  isLoading: false,
  currentUser: null,
  editingConversationId: null,
  deletingConversationId: null,
  messageFeedbackCache: {},
  conversationRatingCache: {},
  ratingModalShown: false,
  ratingInProgress: false,
  pendingNavigation: false,

  getStaticBaseUrl() {
    const apiBase = API_BASE || '';
    if (apiBase.includes('/api/')) {
      return apiBase.substring(0, apiBase.indexOf('/api/'));
    }
    return '';
  },

  getDoctorPhotoUrl(photoPath) {
    const staticBase = this.getStaticBaseUrl();
    if (photoPath.startsWith('doctor_photos/')) {
      return `${staticBase}/${photoPath}`;
    }
    if (photoPath.startsWith('/')) {
      return `${staticBase}${photoPath}`;
    }
    return `${staticBase}/doctor_photos/${photoPath}`;
  },

  renderMarkdown(text) {
    if (!text) return '';
    let html = this.escapeHtml(text);

    // Headings
    html = html
      .replace(/^##\s+(.+)$/gm, '<h2>$1</h2>')
      .replace(/^###\s+(.+)$/gm, '<h3>$1</h3>')
      .replace(/^####\s+(.+)$/gm, '<h4>$1</h4>');

    // Bold and italic
    html = html
      .replace(/`([^`\n]+)`/g, '<code>$1</code>')
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/(?<!\*)\*(?!\s|\*)(.+?)\*(?!\*)/g, '<em>$1</em>');

    // List items: "- x" bullets and "1. x" numbered
    html = html
      .replace(/^\-\s+(.+)$/gm, '<li>$1</li>')
      .replace(/^\d+[.)]\s+(.+)$/gm, '<li data-o>$1</li>');

    // Group lines into blocks: headings, lists, rules, tables, paragraphs
    const htmlBlocks = [];
    for (const block of html.split(/\n{2,}/)) {
      let para = [], list = [], rows = [];
      const flushP = () => { if (para.length) { htmlBlocks.push('<p>' + para.join('<br>') + '</p>'); para = []; } };
      const flushL = () => {
        if (!list.length) return;
        const tag = list[0].startsWith('<li data-o>') ? 'ol' : 'ul';
        htmlBlocks.push(`<${tag}>` + list.map(x => x.replace(' data-o', '')).join('') + `</${tag}>`);
        list = [];
      };
      const flushT = () => {
        if (!rows.length) return;
        const cells = r => r.replace(/^\||\|$/g, '').split('|').map(c => c.trim());
        const body = rows.filter(r => !/^\|?[\s:|-]+\|?$/.test(r));
        const [head, ...rest] = body;
        htmlBlocks.push('<div class="table-scroll"><table><thead><tr>' + cells(head).map(c => `<th>${c}</th>`).join('') +
          '</tr></thead><tbody>' + rest.map(r => '<tr>' + cells(r).map(c => `<td>${c}</td>`).join('') + '</tr>').join('') +
          '</tbody></table></div>');
        rows = [];
      };
      for (const raw of block.split('\n')) {
        const l = raw.trim();
        if (!l) continue;
        if (l.startsWith('<li')) { flushP(); flushT(); list.push(l); }
        else if (/^<h[2-4]>/.test(l)) { flushP(); flushL(); flushT(); htmlBlocks.push(l); }
        else if (/^(-{3,}|\*{3,}|_{3,})$/.test(l)) { flushP(); flushL(); flushT(); htmlBlocks.push('<hr>'); }
        else if (/^\|.+\|$/.test(l)) { flushP(); flushL(); rows.push(l); }
        else { flushL(); flushT(); para.push(l); }
      }
      flushP(); flushL(); flushT();
    }

    html = htmlBlocks.join('\n');

    // Clean up
    html = html.replace(/<p><\/p>/g, '');
    html = html.replace(/<p><br>/g, '<p>');
    html = html.replace(/<br><\/p>/g, '</p>');

    return html;
  },

  init() {
    console.log('[ChatApp] init() called');
    this.bindEvents();
    this.initUserMenu();
    this.verifyUserAndLoad();
  },

  async verifyUserAndLoad() {
    console.log('[ChatApp] verifyUserAndLoad called');
    try {
      const userData = await this.verifyTokenAndGetUser();
      console.log('[ChatApp] verifyTokenAndGetUser result:', userData);
      if (userData && (userData.role === 'patient' || userData.role === 'admin')) {
        this.currentUser = userData;
        this.updateUserDisplay(userData);
        this.loadConversations();
        this.setupWelcomeSuggestions();
      } else {
        console.log('[ChatApp] No valid user data, logging out');
        window.Auth.logout();
      }
    } catch (error) {
      console.error('[ChatApp] User verification failed:', error);
      window.Auth.logout();
    }
  },

  async verifyTokenAndGetUser() {
    console.log('[ChatApp] verifyTokenAndGetUser called');
    const tokenKey = window.getValidTokenKey?.();
    console.log('[ChatApp] tokenKey:', tokenKey);
    if (!tokenKey) {
      console.log('[ChatApp] No token key found');
      return null;
    }
    try {
      const authHeader = window.getAuthHeader?.(tokenKey);
      console.log('[ChatApp] authHeader for /auth/me:', authHeader);
      const response = await fetch(`${API_BASE}/auth/me`, {
        headers: authHeader
      });
      console.log('[ChatApp] /auth/me response status:', response.status);
      if (response.ok) {
        const data = await response.json();
        console.log('[ChatApp] /auth/me data:', data);
        return data;
      }
      return null;
    } catch (error) {
      console.error('[ChatApp] verifyTokenAndGetUser error:', error);
      return null;
    }
  },

  bindEvents() {
    // Conversation history drawer (tablet and mobile)
    const sidebar = document.getElementById('chatSidebar');
    const overlay = document.getElementById('sidebarOverlay');
    const toggle = document.getElementById('sidebarToggle');
    if (sidebar && overlay && toggle) {
      const mq = window.matchMedia('(max-width: 1024px)');
      const setOpen = (open) => {
        if (!mq.matches) {
          sidebar.removeAttribute('aria-hidden');
          sidebar.inert = false;
          overlay.setAttribute('aria-hidden', 'true');
          toggle.setAttribute('aria-expanded', 'false');
          return;
        }
        sidebar.setAttribute('aria-hidden', String(!open));
        sidebar.inert = !open;
        overlay.setAttribute('aria-hidden', String(!open));
        toggle.setAttribute('aria-expanded', String(open));
        if (open) sidebar.querySelector('button')?.focus(); else if (document.activeElement === document.body) toggle.focus();
      };
      toggle.addEventListener('click', () => setOpen(sidebar.getAttribute('aria-hidden') !== 'false'));
      overlay.addEventListener('click', () => setOpen(false));
      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && sidebar.getAttribute('aria-hidden') === 'false') { setOpen(false); toggle.focus(); }
      });
      sidebar.addEventListener('click', (e) => { if (mq.matches && e.target.closest('.conversation-item')) setOpen(false); });
      mq.addEventListener('change', () => setOpen(false));
      setOpen(false);
    }

    // New chat button
    const newChatBtn = document.getElementById('newChatBtn');
    if (newChatBtn) {
      newChatBtn.addEventListener('click', () => this.openNewChatModal());
    }

    // New chat modal buttons
    const cancelNewChatBtn = document.getElementById('cancelNewChatBtn');
    const confirmNewChatBtn = document.getElementById('confirmNewChatBtn');
    if (cancelNewChatBtn) {
      cancelNewChatBtn.addEventListener('click', () => this.closeNewChatModal());
    }
    if (confirmNewChatBtn) {
      confirmNewChatBtn.addEventListener('click', () => this.confirmNewChat());
    }

    // Rename modal buttons
    const cancelRenameBtn = document.getElementById('cancelRenameBtn');
    const confirmRenameBtn = document.getElementById('confirmRenameBtn');
    const renameInput = document.getElementById('renameInput');
    if (cancelRenameBtn) {
      cancelRenameBtn.addEventListener('click', () => this.closeRenameModal());
    }
    if (confirmRenameBtn) {
      confirmRenameBtn.addEventListener('click', () => this.confirmRename());
    }
    if (renameInput) {
      renameInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          this.confirmRename();
        } else if (e.key === 'Escape') {
          this.closeRenameModal();
        }
      });
    }

    // Delete modal buttons
    const cancelDeleteBtn = document.getElementById('cancelDeleteBtn');
    const confirmDeleteBtn = document.getElementById('confirmDeleteBtn');
    if (cancelDeleteBtn) {
      cancelDeleteBtn.addEventListener('click', () => this.closeDeleteModal());
    }
    if (confirmDeleteBtn) {
      confirmDeleteBtn.addEventListener('click', () => this.confirmDelete());
    }

    // Chat form submission
    const chatForm = document.getElementById('chatForm');
    if (chatForm) {
      chatForm.addEventListener('submit', (e) => this.handleSendMessage(e));
    }

    // Chat input auto-resize and send button state
    const chatInput = document.getElementById('chatInput');
    const sendBtn = document.getElementById('chatSendBtn');
    if (chatInput) {
      chatInput.addEventListener('input', () => {
        this.autoResizeTextarea(chatInput);
        this.updateSendButtonState(chatInput, sendBtn);
      });
      chatInput.addEventListener('keydown', (e) => this.handleKeydown(e));
    }
    // Initial send button state
    this.updateSendButtonState(chatInput, sendBtn);

    // Close modal on overlay click
    const newChatModal = document.getElementById('newChatModal');
    if (newChatModal) {
      newChatModal.addEventListener('click', (e) => {
        if (e.target === newChatModal) {
          this.closeNewChatModal();
        }
      });
    }

    const renameModal = document.getElementById('renameModal');
    if (renameModal) {
      renameModal.addEventListener('click', (e) => {
        if (e.target === renameModal) {
          this.closeRenameModal();
        }
      });
    }

    const deleteModal = document.getElementById('deleteModal');
    if (deleteModal) {
      deleteModal.addEventListener('click', (e) => {
        if (e.target === deleteModal) {
          this.closeDeleteModal();
        }
      });
    }

    // Escape key to close modals
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        this.closeNewChatModal();
        this.closeRenameModal();
        this.closeDeleteModal();
        this.closeRatingModal();
        this.closeAllConversationMenus();
      }
    });

    // End Chat button
    const endChatBtn = document.getElementById('endChatBtn');
    if (endChatBtn) {
      endChatBtn.addEventListener('click', () => this.endChatAndRate());
    }

    // MediTrust Brand Logo click - intercept for rating flow
    const brandLogo = document.getElementById('chatBrandLogo');
    if (brandLogo) {
      brandLogo.addEventListener('click', (e) => this.handleBrandLogoClick(e));
    }

    // Rating modal buttons
    const skipRatingBtn = document.getElementById('skipRatingBtn');
    const submitRatingBtn = document.getElementById('submitRatingBtn');
    if (skipRatingBtn) {
      skipRatingBtn.addEventListener('click', () => this.skipRating());
    }
    if (submitRatingBtn) {
      submitRatingBtn.addEventListener('click', () => this.submitRating());
    }

    // Rating modal overlay click
    const ratingModal = document.getElementById('ratingModal');
    if (ratingModal) {
      ratingModal.addEventListener('click', (e) => {
        if (e.target === ratingModal) {
          this.closeRatingModal();
        }
      });
    }

    // Star rating buttons (delegated)
    document.addEventListener('click', (e) => {
      const starBtn = e.target.closest('.star-btn');
      if (starBtn && starBtn.closest('#ratingModal')) {
        this.selectStarRating(parseInt(starBtn.dataset.rating, 10));
      }

      // Feedback buttons (thumbs up/down)
      const copyBtn = e.target.closest('.copy-btn');
      if (copyBtn && copyBtn.closest('#chatMessages')) {
        const text = copyBtn.closest('.message').querySelector('.message-bubble').innerText;
        navigator.clipboard.writeText(text).then(
          () => this.showToast('Response copied', 'success'),
          () => this.showToast('Could not copy. Select the text and copy it manually.', 'error'));
        return;
      }
      const feedbackBtn = e.target.closest('.feedback-btn');
      if (feedbackBtn && feedbackBtn.closest('#chatMessages')) {
        const messageId = feedbackBtn.dataset.messageId;
        const feedbackType = feedbackBtn.dataset.feedback;
        const messageElement = feedbackBtn.closest('.message');
        if (messageId && feedbackType && messageElement) {
          this.handleMessageFeedback(messageElement, messageId, feedbackType);
        }
      }

      // Book Appointment buttons in doctor recommendations
      const bookBtn = e.target.closest('.btn-book-appointment');
      if (bookBtn) {
        e.preventDefault();
        const doctorName = bookBtn.getAttribute('data-doctor');
        const doctorId = bookBtn.getAttribute('data-doctor-id');
        const department = bookBtn.getAttribute('data-department');
        this.handleBookAppointmentFromChat(doctorName, doctorId, department);
      }
    });

    // Star rating hover preview (delegated)
    document.addEventListener('mouseover', (e) => {
      const starBtn = e.target.closest('.star-btn');
      if (starBtn && starBtn.closest('#ratingModal') && !this.selectedRating) {
        this.previewStarRating(parseInt(starBtn.dataset.rating, 10));
      }
    });

    document.addEventListener('mouseout', (e) => {
      const starBtn = e.target.closest('.star-btn');
      if (starBtn && starBtn.closest('#ratingModal') && !this.selectedRating) {
        this.clearStarRatingPreview();
      }
    });

    // Show rating modal when user tries to leave page
    window.addEventListener('beforeunload', (e) => this.handleBeforeUnload(e));

    // Show rating modal on browser back/forward navigation
    window.addEventListener('popstate', (e) => this.handlePopState(e));
  },

  initUserMenu() {
    const userMenuTrigger = document.getElementById('userMenuTrigger');
    const userDropdown = document.getElementById('userDropdown');
    const logoutBtn = document.getElementById('logoutBtn');

    if (userMenuTrigger && userDropdown) {
      function toggleDropdown() {
        const isOpen = userDropdown.getAttribute('aria-hidden') === 'false';
        userDropdown.setAttribute('aria-hidden', isOpen ? 'true' : 'false');
        userMenuTrigger.setAttribute('aria-expanded', (!isOpen).toString());
      }

      userMenuTrigger.addEventListener('click', (e) => {
        e.stopPropagation();
        toggleDropdown();
      });

      document.addEventListener('click', (e) => {
        if (!userMenuTrigger.contains(e.target) && !userDropdown.contains(e.target)) {
          userDropdown.setAttribute('aria-hidden', 'true');
          userMenuTrigger.setAttribute('aria-expanded', 'false');
        }
      });

      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          userDropdown.setAttribute('aria-hidden', 'true');
          userMenuTrigger.setAttribute('aria-expanded', 'false');
        }
      });
    }

    if (logoutBtn) {
      logoutBtn.addEventListener('click', () => {
        window.Auth.logout();
      });
    }
  },

  setupWelcomeSuggestions() {
    document.querySelectorAll('.suggestion-chip').forEach(chip => {
      chip.addEventListener('click', () => {
        const suggestion = chip.getAttribute('data-suggestion');
        if (suggestion) {
          this.startNewConversation(suggestion);
        }
      });
    });
  },

  async loadConversations() {
    // Only show loading if we don't have conversations yet
    if (this.conversations.length === 0) {
      this.showConversationsLoading();
    }
    try {
      const response = await fetch(`${API_BASE}/chat/conversations`, {
        headers: this.getAuthHeader()
      });

      if (response.status === 401) {
        // Token expired or invalid
        window.Auth.logout();
        return;
      }

      if (!response.ok) {
        throw new Error('Failed to load conversations');
      }

      const data = await response.json();
      this.conversations = (data.conversations || []).map(conv => ({
        id: conv.id,
        title: conv.title,
        preview: conv.preview,
        updatedAt: conv.last_message_at || conv.updated_at || conv.created_at || new Date().toISOString()
      }));
      this.renderConversations();
    } catch (error) {
      console.error('Failed to load conversations:', error);
      // Only show error if we have no conversations to display
      if (this.conversations.length === 0) {
        this.showConversationsError();
      }
    }
  },

  async loadConversation(conversationId) {
    console.log('[ChatApp] loadConversation: conversationId=%s, currentConversationId=%s',
                conversationId, this.currentConversationId);
    // Check if current conversation needs rating before switching
    if (this.currentConversationId && this.currentConversationId !== conversationId) {
      await this.checkAndShowRatingPrompt();
      // If rating modal is shown, don't switch conversations yet
      if (this.ratingModalShown) {
        return;
      }
    }

    this.showMessagesLoading();
    try {
      const response = await fetch(`${API_BASE}/chat/conversations/${conversationId}`, {
        headers: this.getAuthHeader()
      });

      if (response.status === 401) {
        window.Auth.logout();
        return;
      }

      if (response.status === 404) {
        this.showMessagesError('Conversation not found');
        return;
      }

      if (!response.ok) {
        throw new Error('Failed to load conversation');
      }

      const data = await response.json();
      console.log('[ChatApp] loadConversation response: conversation_id=%s, message_count=%d',
                  data.id, (data.messages || []).length);
      if (data.messages && data.messages.length > 0) {
        console.log('[ChatApp] loadConversation message IDs:',
                    data.messages.map(m => `${m.role}:${m.id}`).join(', '));
      }
      this.currentConversationId = data.id;
      this.renderMessages(data.messages || []);
      await this.loadMessageFeedbackForConversation(data.id);
      this.showChatWindow();
      this.updateEndChatButtonVisibility();
      this.renderConversations(); // Update active state
    } catch (error) {
      console.error('[ChatApp] Failed to load conversation:', error);
      this.showMessagesError('Failed to load conversation');
    }
  },

  async sendMessage(message, conversationId = null) {
    console.log('[ChatApp] sendMessage called, conversationId:', conversationId);
    const authHeader = this.getAuthHeader();
    console.log('[ChatApp] sendMessage authHeader:', authHeader);

    try {
      const response = await fetch(`${API_BASE}/chat/message`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...authHeader
        },
        body: JSON.stringify({
          message,
          conversation_id: conversationId
        })
      });

      console.log('[ChatApp] sendMessage response status:', response.status);

      if (response.status === 401) {
        console.log('[ChatApp] 401 Unauthorized - logging out');
        window.Auth.logout();
        return null;
      }

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        console.error('[ChatApp] sendMessage error:', errorData);
        throw new Error(errorData.detail || 'Failed to send message');
      }

      const result = await response.json();
      console.log('[ChatApp] sendMessage success:', result);
      return result;
    } catch (error) {
      console.error('[ChatApp] sendMessage failed:', error);
      throw error;
    }
  },

  async deleteConversation(conversationId) {
    try {
      const response = await fetch(`${API_BASE}/chat/conversations/${conversationId}`, {
        method: 'DELETE',
        headers: this.getAuthHeader()
      });

      if (response.status === 401) {
        window.Auth.logout();
        return false;
      }

      if (!response.ok) {
        throw new Error('Failed to delete conversation');
      }

      return true;
    } catch (error) {
      console.error('Failed to delete conversation:', error);
      throw error;
    }
  },

  async renameConversation(conversationId, newTitle) {
    try {
      const response = await fetch(`${API_BASE}/chat/conversations/${conversationId}`, {
        method: 'PATCH',
        headers: {
          'Content-Type': 'application/json',
          ...this.getAuthHeader()
        },
        body: JSON.stringify({ title: newTitle })
      });

      if (response.status === 401) {
        window.Auth.logout();
        return null;
      }

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || 'Failed to rename conversation');
      }

      return await response.json();
    } catch (error) {
      console.error('Failed to rename conversation:', error);
      throw error;
    }
  },

  async submitMessageFeedback(conversationId, messageId, feedbackType) {
    console.log('[ChatApp] submitMessageFeedback: conversationId=%s, messageId=%s, feedbackType=%s',
                conversationId, messageId, feedbackType);
    try {
      const response = await fetch(`${API_BASE}/chat/feedback`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...this.getAuthHeader()
        },
        body: JSON.stringify({
          conversation_id: conversationId,
          message_id: messageId,
          feedback_type: feedbackType
        })
      });

      console.log('[ChatApp] submitMessageFeedback response status:', response.status);

      if (response.status === 401) {
        window.Auth.logout();
        return null;
      }

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        console.error('[ChatApp] submitMessageFeedback error:', errorData);
        throw new Error(errorData.detail || 'Failed to submit feedback');
      }

      const result = await response.json();
      console.log('[ChatApp] submitMessageFeedback success:', result);
      return result;
    } catch (error) {
      console.error('[ChatApp] Failed to submit message feedback:', error);
      throw error;
    }
  },

  async getMessageFeedback(conversationId, messageId) {
    try {
      const response = await fetch(`${API_BASE}/chat/feedback/${messageId}?conversation_id=${conversationId}`, {
        headers: this.getAuthHeader()
      });

      if (response.status === 401) {
        window.Auth.logout();
        return null;
      }

      if (response.status === 404) {
        return null;
      }

      if (!response.ok) {
        throw new Error('Failed to get feedback');
      }

      return await response.json();
    } catch (error) {
      console.error('Failed to get message feedback:', error);
      return null;
    }
  },

  async submitConversationRating(conversationId, rating) {
    try {
      const response = await fetch(`${API_BASE}/chat/conversations/${conversationId}/rate`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...this.getAuthHeader()
        },
        body: JSON.stringify({ rating })
      });

      if (response.status === 401) {
        window.Auth.logout();
        return null;
      }

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || 'Failed to submit rating');
      }

      return await response.json();
    } catch (error) {
      console.error('Failed to submit conversation rating:', error);
      throw error;
    }
  },

  async getConversationRatingStatus(conversationId) {
    if (this.conversationRatingCache[conversationId] !== undefined) {
      return this.conversationRatingCache[conversationId];
    }

    try {
      const response = await fetch(`${API_BASE}/chat/conversations/${conversationId}/rate`, {
        headers: this.getAuthHeader()
      });

      if (response.status === 401) {
        window.Auth.logout();
        return { rated: false };
      }

      if (response.status === 404) {
        return { rated: false };
      }

      if (!response.ok) {
        throw new Error('Failed to get rating status');
      }

      const status = await response.json();
      this.conversationRatingCache[conversationId] = status;
      return status;
    } catch (error) {
      console.error('Failed to get conversation rating status:', error);
      return { rated: false };
    }
  },

  async dismissConversationRating(conversationId) {
    try {
      const response = await fetch(`${API_BASE}/chat/conversations/${conversationId}/dismiss-rating`, {
        method: 'POST',
        headers: this.getAuthHeader()
      });

      if (response.status === 401) {
        window.Auth.logout();
        return false;
      }

      if (!response.ok) {
        throw new Error('Failed to dismiss rating');
      }

      return true;
    } catch (error) {
      console.error('Failed to dismiss conversation rating:', error);
      return false;
    }
  },

  async startNewConversation(initialMessage = null) {
    // Check if current conversation needs rating before starting new
    if (this.currentConversationId) {
      await this.checkAndShowRatingPrompt();
      // If rating modal is shown, don't start new conversation yet
      if (this.ratingModalShown) {
        return;
      }
    }

    this.currentConversationId = null;
    this.showChatWindow();
    this.renderMessages([]);
    this.updateEndChatButtonVisibility();
    this.renderConversations(); // Clear active state

    if (initialMessage) {
      this.addMessage('user', initialMessage);
      this.sendMessageToBackend(initialMessage, null);
    }
  },

  async sendMessageToBackend(message, conversationId) {
    console.log('[ChatApp] sendMessageToBackend: message=%s, conversationId=%s, currentConversationId=%s',
                message.substring(0, 50), conversationId, this.currentConversationId);
    this.showTypingIndicator();
    this.setInputDisabled(true);

    try {
      const response = await this.sendMessage(message, conversationId);

      if (!response) {
        this.hideTypingIndicator();
        return; // Auth error handled in sendMessage (logout)
      }

      console.log('[ChatApp] sendMessageToBackend response: conversation_id=%s, assistant_message_id=%s',
                  response.conversation_id, response.assistant_message.id);

      this.hideTypingIndicator();

      // Add assistant message with backend message ID, doctor recommendations, and disclaimer
      this.addMessage('assistant', response.assistant_message.content, false, response.assistant_message.id, response.doctor_recommendations, response.disclaimer);

      // Update conversation ID if new conversation was created
      const isNewConversation = !this.currentConversationId;
      if (isNewConversation) {
        this.currentConversationId = response.conversation_id;
        // Optimistically add new conversation to sidebar immediately
        // Use assistant message timestamp from backend (UTC ISO string)
        this.addConversationToSidebar(response.conversation_id, message, response.assistant_message.timestamp);
        this.updateEndChatButtonVisibility();
      }

      // Refresh conversations list to get updated preview/title from backend
      await this.loadConversations();
    } catch (error) {
      this.hideTypingIndicator();
      this.addMessage('assistant', `Error: ${error.message}`, true);
    } finally {
      this.setInputDisabled(false);
    }
  },

  addConversationToSidebar(conversationId, firstMessage, timestamp) {
    const title = firstMessage.length > 50 ? firstMessage.substring(0, 50) + '...' : firstMessage;
    const preview = firstMessage.length > 100 ? firstMessage.substring(0, 100) + '...' : firstMessage;
    // Use backend timestamp if provided, otherwise fallback to current time
    const updatedAt = timestamp || new Date().toISOString();

    // Check if conversation already exists in list
    const exists = this.conversations.some(c => c.id === conversationId);
    if (!exists) {
      this.conversations.unshift({
        id: conversationId,
        title: title,
        preview: preview,
        updatedAt: updatedAt
      });
      this.renderConversations();
    }
  },

  async handleSendMessage(e) {
    console.log('[ChatApp] handleSendMessage called');
    e.preventDefault();

    const input = document.getElementById('chatInput');
    const sendBtn = document.getElementById('chatSendBtn');

    console.log('[ChatApp] input value:', input?.value);
    console.log('[ChatApp] isLoading:', this.isLoading);

    if (!input || !input.value.trim() || this.isLoading) {
      console.log('[ChatApp] Early return - input missing, empty, or loading');
      return;
    }

    const message = input.value.trim();
    input.value = '';
    input.style.height = 'auto';
    this.updateSendButtonState(input, sendBtn);

    // Show chat window if this is a new conversation (welcome state)
    if (!this.currentConversationId) {
      this.showChatWindow();
    }

    // Add user message immediately
    this.addMessage('user', message);

    // Send to backend (handles loading state and button disabling)
    console.log('[ChatApp] Calling sendMessageToBackend');
    await this.sendMessageToBackend(message, this.currentConversationId);

    // Sync button state with input content (empty after send)
    this.updateSendButtonState(input, sendBtn);
    input.focus();
  },

  addMessage(role, content, error = false, messageId = null, doctorRecommendations = [], disclaimer = '') {
    const message = {
      id: messageId || 'msg_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9),
      role,
      content,
      timestamp: new Date().toISOString(),
      error,
      doctor_recommendations: doctorRecommendations,
      disclaimer: disclaimer
    };

    const container = document.getElementById('chatMessages');
    if (container) {
      container.insertAdjacentHTML('beforeend', this.createMessageHTML(message));
      this.scrollToBottom();
    }
  },

  renderMessages(messages) {
    const container = document.getElementById('chatMessages');
    if (!container) return;

    if (!messages || messages.length === 0) {
      container.innerHTML = '';
      return;
    }

    container.innerHTML = messages.map(msg => this.createMessageHTML(msg)).join('');
    this.scrollToBottom();
  },

  createMessageHTML(msg) {
    const isUser = msg.role === 'user';
    const avatar = isUser ? 'U' : 'AI';
    const time = this.formatTime(msg.timestamp);
    const errorClass = msg.error ? 'message-error' : '';

    let feedbackHTML = '';
    if (!isUser && !msg.error) {
      const cacheKey = `${this.currentConversationId}:${msg.id}`;
      const savedFeedback = this.messageFeedbackCache[cacheKey];
      const positiveActive = savedFeedback === 'positive' ? 'active' : '';
      const negativeActive = savedFeedback === 'negative' ? 'active' : '';

      feedbackHTML = `
        <div class="message-feedback" role="group" aria-label="Message actions">
          <button type="button" class="feedback-btn copy-btn" aria-label="Copy response">
            <svg width="20" height="20" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z"></path></svg>
          </button>
          <button type="button" class="feedback-btn ${positiveActive}" data-feedback="positive" data-message-id="${msg.id}" aria-label="Thumbs up" aria-pressed="${savedFeedback === 'positive'}">
            <svg width="20" height="20" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" d="M14 10h4.764a2 2 0 011.789 2.894l-3.5 7A2 2 0 0115.263 21h-4.017c-.163 0-.326-.02-.485-.06L7 20m7-10V5a2 2 0 00-2-2h-.095c-.5 0-.905.405-.905.905 0 .714-.211 1.412-.608 2.006L7 11v9m7-10h-2M7 20H5a2 2 0 01-2-2v-6a2 2 0 012-2h2.5"></path></svg>
          </button>
          <button type="button" class="feedback-btn ${negativeActive}" data-feedback="negative" data-message-id="${msg.id}" aria-label="Thumbs down" aria-pressed="${savedFeedback === 'negative'}">
            <svg width="20" height="20" fill="none" stroke="currentColor" viewBox="0 0 24 24" style="transform:rotate(180deg)"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" d="M14 10h4.764a2 2 0 011.789 2.894l-3.5 7A2 2 0 0115.263 21h-4.017c-.163 0-.326-.02-.485-.06L7 20m7-10V5a2 2 0 00-2-2h-.095c-.5 0-.905.405-.905.905 0 .714-.211 1.412-.608 2.006L7 11v9m7-10h-2M7 20H5a2 2 0 01-2-2v-6a2 2 0 012-2h2.5"></path></svg>
          </button>
        </div>
      `;
    }

    // Doctor recommendations HTML
    let doctorRecommendationsHTML = '';
    if (!isUser && !msg.error && msg.doctor_recommendations && msg.doctor_recommendations.length > 0) {
      doctorRecommendationsHTML = `
        <div class="doctor-recommendations" role="section" aria-label="Recommended doctors">
          <div class="doctor-recommendations-header">
            <svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M17 20h5v-2a3 3 0 00-5.356-1.857M17 20H7m10 0v-2c0-.656-.126-1.283-.356-1.857M7 20H2v-2a3 3 0 015.356-1.857M7 20v-2c0-.656.126-1.283.356-1.857m0 0a5.002 5.002 0 019.288 0M15 7a3 3 0 11-6 0 3 3 0 016 0zm6 3a2 2 0 11-4 0 2 2 0 014 0zM7 10a2 2 0 11-4 0 2 2 0 014 0z"></path></svg>
            <span>Recommended Specialists</span>
          </div>
          <div class="doctor-recommendations-list">
            ${msg.doctor_recommendations.map(doc => `
              <div class="doctor-recommendation-card">
                <div class="doctor-rec-avatar">
                  <img src="${this.getDoctorPhotoUrl(doc.photo_path)}" alt="${doc.name}" loading="lazy" onerror="this.style.display='none'; this.nextElementSibling.style.display='block';">
                  <svg class="fallback-avatar" width="36" height="36" fill="none" stroke="currentColor" viewBox="0 0 24 24" style="display:none;" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z"></path></svg>
                </div>
                <div class="doctor-rec-info">
                  <h4 class="doctor-rec-name">${this.escapeHtml(doc.name)}</h4>
                  <p class="doctor-rec-qualification">${this.escapeHtml(doc.qualifications)}</p>
                  <p class="doctor-rec-specialization">${this.escapeHtml(doc.specialization)}</p>
                  <div class="doctor-rec-details">
                    <span><strong>Experience:</strong> ${doc.experience_years}+ years</span>
                    <span><strong>Phone:</strong> ${this.escapeHtml(doc.phone)}</span>
                    <span><strong>Hours:</strong> ${this.escapeHtml(doc.available_from)} - ${this.escapeHtml(doc.available_to)}</span>
                  </div>
                  <p class="doctor-rec-reason">${this.escapeHtml(doc.match_reason)}</p>
                </div>
                <a href="index.html#appointment" class="btn btn-primary btn-sm btn-book-appointment" data-doctor="${this.escapeHtml(doc.name)}" data-doctor-id="${this.escapeHtml(doc.doctor_id)}" data-department="${this.getDepartmentKey(doc.specialization)}" target="_blank" rel="noopener">
                  Book Appointment
                </a>
              </div>
            `).join('')}
          </div>
        </div>
      `;
    }

    let disclaimerHTML = '';
    if (!isUser && !msg.error && msg.disclaimer) {
      disclaimerHTML = `<div class="message-disclaimer">${this.renderMarkdown(msg.disclaimer)}</div>`;
    }

    const bubbleContent = isUser
        ? this.escapeHtml(msg.content)
        : this.renderMarkdown(msg.content);

    return `
      <div class="message ${isUser ? 'message-user' : 'message-assistant'} ${errorClass}" data-message-id="${msg.id}">
        <div class="message-avatar">${avatar}</div>
        <div class="message-content">
          <div class="message-bubble ${errorClass}">${bubbleContent}</div>
          ${doctorRecommendationsHTML}
          ${disclaimerHTML}
          <div class="message-meta">
            <span class="message-time">${time}</span>
            ${feedbackHTML}
          </div>
        </div>
      </div>
    `;
  },

  getDepartmentKey(specialization) {
    const spec = specialization.toLowerCase();
    if (spec.includes('cardio')) return 'cardiology';
    if (spec.includes('neuro')) return 'neurology';
    if (spec.includes('derma') || spec.includes('skin') || spec.includes('hair') || spec.includes('nail')) return 'dermatology';
    if (spec.includes('ortho') || spec.includes('bone') || spec.includes('joint')) return 'orthopedics';
    if (spec.includes('gyne') || spec.includes('women') || spec.includes('pregnan')) return 'gynecology';
    if (spec.includes('general') || spec.includes('physician') || spec.includes('medicine')) return 'medicine';
    return 'medicine';
  },

  renderConversations() {
    const list = document.getElementById('conversationList');
    const empty = document.getElementById('conversationEmpty');

    if (!list) return;

    if (this.conversations.length === 0) {
      if (empty) empty.classList.remove('hidden');
      list.innerHTML = '';
      return;
    }

    if (empty) empty.classList.add('hidden');

    list.innerHTML = this.conversations.map(conv => `
      <div class="conversation-wrapper" data-conversation-id="${conv.id}">
        <button type="button" class="conversation-item ${conv.id === this.currentConversationId ? 'active' : ''}"
                data-conversation-id="${conv.id}"
                aria-label="Open conversation: ${this.escapeHtml(conv.title)}">
          <div class="conversation-avatar">${conv.title.charAt(0).toUpperCase()}</div>
          <div class="conversation-content">
            <div class="conversation-title">${this.escapeHtml(conv.title)}</div>
            <div class="conversation-preview">${this.escapeHtml(conv.preview || 'No messages yet')}</div>
          </div>
          <span class="conversation-time">${this.formatTime(conv.updatedAt)}</span>
        </button>
        <div class="conversation-menu">
          <button type="button" class="conversation-menu-trigger" aria-label="Conversation options" aria-expanded="false" aria-haspopup="true" data-conversation-id="${conv.id}">
            <svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 5v.01M12 12v.01M12 19v.01M12 6a1 1 0 110-2 1 1 0 010 2zm0 7a1 1 0 110-2 1 1 0 010 2zm0 7a1 1 0 110-2 1 1 0 010 2z"></path></svg>
          </button>
          <div class="conversation-dropdown" role="menu" aria-hidden="true">
            <button type="button" class="dropdown-item" role="menuitem" data-action="rename" data-conversation-id="${conv.id}">
              <svg width="16" height="16" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z"></path></svg>
              <span>Rename</span>
            </button>
            <button type="button" class="dropdown-item dropdown-item-danger" role="menuitem" data-action="delete" data-conversation-id="${conv.id}">
              <svg width="16" height="16" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"></path></svg>
              <span>Delete</span>
            </button>
          </div>
        </div>
      </div>
    `).join('');

    // Bind conversation clicks (only on the main button, not the menu)
    list.querySelectorAll('.conversation-item').forEach(item => {
      item.addEventListener('click', () => {
        const id = item.getAttribute('data-conversation-id');
        this.loadConversation(id);
      });
    });

    // Bind menu triggers
    list.querySelectorAll('.conversation-menu-trigger').forEach(trigger => {
      trigger.addEventListener('click', (e) => {
        e.stopPropagation();
        this.toggleConversationMenu(trigger);
      });
      // Keyboard support: Enter/Space to open
      trigger.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          e.stopPropagation();
          this.toggleConversationMenu(trigger);
        }
      });
    });

    // Bind menu actions
    list.querySelectorAll('.conversation-dropdown .dropdown-item').forEach(item => {
      item.addEventListener('click', (e) => {
        e.stopPropagation();
        const action = item.getAttribute('data-action');
        const id = item.getAttribute('data-conversation-id');
        if (action === 'rename') {
          this.openRenameModal(id);
        } else if (action === 'delete') {
          this.openDeleteModal(id);
        }
        this.closeAllConversationMenus();
      });
    });

    // Close menus on outside click
    document.addEventListener('click', (e) => {
      const clickedMenu = e.target.closest('.conversation-menu');
      const clickedPortal = e.target.closest('.conversation-dropdown-portal');
      if (!clickedMenu && !clickedPortal) {
        this.closeAllConversationMenus();
      }
    });
  },

  toggleConversationMenu(trigger) {
    const dropdown = trigger.nextElementSibling;
    const isOpen = dropdown.getAttribute('aria-hidden') === 'false';

    if (isOpen) {
      this.closeConversationMenu(trigger, dropdown);
    } else {
      this.openConversationMenu(trigger, dropdown);
    }
  },

  openConversationMenu(trigger, dropdown) {
    // Close any other open menus first
    this.closeAllConversationMenus();

    // Clone dropdown for portal (to avoid sidebar overflow clipping)
    const portalDropdown = dropdown.cloneNode(true);
    portalDropdown.classList.add('conversation-dropdown-portal');
    portalDropdown.setAttribute('role', 'menu');
    portalDropdown.setAttribute('aria-hidden', 'false');

    // Set explicit width before appending to measure correctly
    portalDropdown.style.width = '165px';
    portalDropdown.style.minWidth = '160px';
    portalDropdown.style.maxWidth = '180px';

    // Append to body first to measure
    document.body.appendChild(portalDropdown);

    const triggerRect = trigger.getBoundingClientRect();
    const dropdownRect = portalDropdown.getBoundingClientRect();
    portalDropdown.style.position = 'fixed';
    portalDropdown.style.top = `${triggerRect.bottom + 4}px`;
    // Align right edge of dropdown with right edge of trigger
    let left = triggerRect.right - dropdownRect.width;
    // Ensure it doesn't go off-screen left
    if (left < 8) {
      left = 8;
    }
    // Ensure it doesn't go off-screen right
    const viewportWidth = window.innerWidth;
    if (left + dropdownRect.width > viewportWidth - 8) {
      left = viewportWidth - dropdownRect.width - 8;
    }
    portalDropdown.style.left = `${left}px`;
    portalDropdown.style.zIndex = '2100';

    // Re-bind action events for the portal dropdown
    portalDropdown.querySelectorAll('.dropdown-item').forEach(item => {
      item.addEventListener('click', (e) => {
        e.stopPropagation();
        const action = item.getAttribute('data-action');
        const id = item.getAttribute('data-conversation-id');
        if (action === 'rename') {
          this.openRenameModal(id);
        } else if (action === 'delete') {
          this.openDeleteModal(id);
        }
        this.closeAllConversationMenus();
      });
    });

    // Store reference to portal dropdown on trigger for cleanup
    trigger._portalDropdown = portalDropdown;

    // Update ARIA on original trigger
    dropdown.setAttribute('aria-hidden', 'true');
    trigger.setAttribute('aria-expanded', 'true');

    // Focus first menu item for keyboard accessibility
    const firstItem = portalDropdown.querySelector('.dropdown-item');
    if (firstItem) {
      firstItem.focus();
    }

    // Handle keyboard navigation within dropdown
    portalDropdown.addEventListener('keydown', (e) => this.handleDropdownKeydown(e, portalDropdown, trigger));
  },

  closeConversationMenu(trigger, dropdown) {
    // Remove portal dropdown if exists
    if (trigger._portalDropdown) {
      trigger._portalDropdown.remove();
      trigger._portalDropdown = null;
    }
    dropdown.setAttribute('aria-hidden', 'true');
    trigger.setAttribute('aria-expanded', 'false');
  },

  closeAllConversationMenus() {
    document.querySelectorAll('.conversation-menu-trigger').forEach(trigger => {
      const dropdown = trigger.nextElementSibling;
      if (trigger._portalDropdown) {
        trigger._portalDropdown.remove();
        trigger._portalDropdown = null;
      }
      if (dropdown) {
        dropdown.setAttribute('aria-hidden', 'true');
      }
      trigger.setAttribute('aria-expanded', 'false');
    });
    // Also clean up any orphaned portal dropdowns
    document.querySelectorAll('.conversation-dropdown-portal').forEach(el => el.remove());
  },

  handleDropdownKeydown(e, portalDropdown, trigger) {
    const items = portalDropdown.querySelectorAll('.dropdown-item');
    const currentIndex = Array.from(items).findIndex(item => item === document.activeElement);

    if (e.key === 'ArrowDown') {
      e.preventDefault();
      const nextIndex = (currentIndex + 1) % items.length;
      items[nextIndex].focus();
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      const prevIndex = (currentIndex - 1 + items.length) % items.length;
      items[prevIndex].focus();
    } else if (e.key === 'Escape' || e.key === 'Tab') {
      e.preventDefault();
      this.closeConversationMenu(trigger, trigger.nextElementSibling);
      trigger.focus();
    } else if (e.key === 'Enter' || e.key === ' ') {
      // Let the click handler handle Enter/Space on menu items
      if (e.target.classList.contains('dropdown-item')) {
        e.target.click();
      }
    }
  },

  openRenameModal(conversationId) {
    const conv = this.conversations.find(c => c.id === conversationId);
    if (!conv) return;

    this.editingConversationId = conversationId;

    const modal = document.getElementById('renameModal');
    const input = document.getElementById('renameInput');
    const errorEl = document.getElementById('renameError');

    if (modal && input) {
      input.value = conv.title;
      input.focus();
      input.select();
      if (errorEl) errorEl.textContent = '';
      modal.classList.add('active');
      modal.setAttribute('aria-hidden', 'false');
      document.body.style.overflow = 'hidden';
    }
  },

  closeRenameModal() {
    const modal = document.getElementById('renameModal');
    if (modal) {
      modal.classList.remove('active');
      modal.setAttribute('aria-hidden', 'true');
      document.body.style.overflow = '';
    }
    this.editingConversationId = null;
  },

  async confirmRename() {
    const input = document.getElementById('renameInput');
    const errorEl = document.getElementById('renameError');
    const newTitle = input?.value?.trim();

    if (!newTitle) {
      if (errorEl) errorEl.textContent = 'Title cannot be empty';
      input?.focus();
      return;
    }

    if (newTitle.length > 200) {
      if (errorEl) errorEl.textContent = 'Title must be 200 characters or less';
      input?.focus();
      return;
    }

    try {
      const result = await this.renameConversation(this.editingConversationId, newTitle);
      if (result) {
        // Update local conversation list
        const idx = this.conversations.findIndex(c => c.id === this.editingConversationId);
        if (idx !== -1) {
          this.conversations[idx].title = result.title;
          this.renderConversations();
        }
        this.closeRenameModal();
      }
    } catch (error) {
      if (errorEl) errorEl.textContent = error.message;
    }
  },

  openDeleteModal(conversationId) {
    this.deletingConversationId = conversationId;
    const modal = document.getElementById('deleteModal');
    if (modal) {
      modal.classList.add('active');
      modal.setAttribute('aria-hidden', 'false');
      document.body.style.overflow = 'hidden';
    }
  },

  closeDeleteModal() {
    const modal = document.getElementById('deleteModal');
    if (modal) {
      modal.classList.remove('active');
      modal.setAttribute('aria-hidden', 'true');
      document.body.style.overflow = '';
    }
    this.deletingConversationId = null;
  },

  async confirmDelete() {
    try {
      const success = await this.deleteConversation(this.deletingConversationId);
      if (success) {
        // Remove from local list
        this.conversations = this.conversations.filter(c => c.id !== this.deletingConversationId);
        this.renderConversations();

        // If deleted conversation was active, clear chat window
        if (this.currentConversationId === this.deletingConversationId) {
          this.currentConversationId = null;
          this.renderMessages([]);
          this.hideChatWindow();
          // Optionally load the first available conversation
          if (this.conversations.length > 0) {
            this.loadConversation(this.conversations[0].id);
          }
        }

        this.closeDeleteModal();
      }
    } catch (error) {
      console.error('Delete failed:', error);
      // Could show error in modal, for now just close
      this.closeDeleteModal();
    }
  },

  async handleMessageFeedback(messageElement, messageId, feedbackType) {
    console.log('[ChatApp] handleMessageFeedback: messageId=%s, feedbackType=%s, currentConversationId=%s',
                messageId, feedbackType, this.currentConversationId);
    if (!this.currentConversationId) {
      console.warn('[ChatApp] handleMessageFeedback: No currentConversationId, aborting');
      return;
    }

    const conversationId = this.currentConversationId;
    const cacheKey = `${conversationId}:${messageId}`;

    try {
      const result = await this.submitMessageFeedback(conversationId, messageId, feedbackType);
      if (result) {
        this.messageFeedbackCache[cacheKey] = result.feedback_type;
        this.updateMessageFeedbackUI(messageElement, result.feedback_type);
        console.log('[ChatApp] handleMessageFeedback: UI updated for messageId=%s', messageId);
      }
    } catch (error) {
      console.error('[ChatApp] Failed to submit feedback:', error);
      this.showToast('Failed to submit feedback. Please try again.', 'error');
    }
  },

  updateMessageFeedbackUI(messageElement, feedbackType) {
    const thumbsUp = messageElement.querySelector('.feedback-btn[data-feedback="positive"]');
    const thumbsDown = messageElement.querySelector('.feedback-btn[data-feedback="negative"]');
    if (thumbsUp) thumbsUp.classList.toggle('active', feedbackType === 'positive');
    if (thumbsDown) thumbsDown.classList.toggle('active', feedbackType === 'negative');
  },

  handleBookAppointmentFromChat(doctorName, doctorId, department) {
    // Navigate to the main website appointment section
    window.location.href = `index.html#appointment`;

    // Store the doctor selection in sessionStorage for the appointment page to pick up
    sessionStorage.setItem('preselectedDoctor', JSON.stringify({
      name: doctorName,
      doctorId: doctorId,
      department: department
    }));

    this.showToast(`Redirecting to book appointment with ${doctorName}`, 'info');
  },

  async loadMessageFeedbackForConversation(conversationId) {
    const container = document.getElementById('chatMessages');
    if (!container) return;

    const assistantMessages = container.querySelectorAll('.message-assistant[data-message-id]');
    for (const msgEl of assistantMessages) {
      const messageId = msgEl.dataset.messageId;
      const cacheKey = `${conversationId}:${messageId}`;
      let feedbackType = this.messageFeedbackCache[cacheKey];

      if (!feedbackType) {
        const feedback = await this.getMessageFeedback(conversationId, messageId);
        if (feedback) {
          feedbackType = feedback.feedback_type;
          this.messageFeedbackCache[cacheKey] = feedbackType;
        }
      }

      if (feedbackType) {
        this.updateMessageFeedbackUI(msgEl, feedbackType);
      }
    }
  },

  updateEndChatButtonVisibility() {
    const endChatBtn = document.getElementById('endChatBtn');
    if (endChatBtn) {
      if (this.currentConversationId) {
        endChatBtn.style.display = 'inline-flex';
      } else {
        endChatBtn.style.display = 'none';
      }
    }
  },

  openRatingModal() {
    if (!this.currentConversationId) return;

    const modal = document.getElementById('ratingModal');
    const submitBtn = document.getElementById('submitRatingBtn');
    const starButtons = modal?.querySelectorAll('.star-btn');
    const hint = document.getElementById('ratingHint');

    if (modal && submitBtn) {
      this.resetRatingModal();
      modal.classList.add('active');
      modal.setAttribute('aria-hidden', 'false');
      document.body.style.overflow = 'hidden';
      this.ratingModalShown = true;

      if (starButtons) {
        starButtons.forEach(btn => btn.focus());
      }
    }
  },

  closeRatingModal() {
    const modal = document.getElementById('ratingModal');
    if (modal) {
      modal.classList.remove('active');
      modal.setAttribute('aria-hidden', 'true');
      document.body.style.overflow = '';
    }
    this.ratingModalShown = false;
    // Reset navigation flags if modal is closed without completing
    if (this.pendingNavigation) {
      this.pendingNavigation = false;
      this.ratingInProgress = false;
    }
  },

  resetRatingModal() {
    const starButtons = document.querySelectorAll('#ratingModal .star-btn');
    const submitBtn = document.getElementById('submitRatingBtn');
    const hint = document.getElementById('ratingHint');

    starButtons.forEach(btn => {
      btn.classList.remove('selected');
      btn.setAttribute('aria-checked', 'false');
    });
    if (submitBtn) submitBtn.disabled = true;
    if (hint) hint.textContent = 'Tap a star to rate';
    this.selectedRating = 0;
  },

  selectStarRating(rating) {
    this.selectedRating = rating;
    const starButtons = document.querySelectorAll('#ratingModal .star-btn');
    const submitBtn = document.getElementById('submitRatingBtn');
    const hint = document.getElementById('ratingHint');

    starButtons.forEach(btn => {
      const btnRating = parseInt(btn.dataset.rating, 10);
      if (btnRating <= rating) {
        btn.classList.add('selected');
        btn.setAttribute('aria-checked', 'true');
      } else {
        btn.classList.remove('selected');
        btn.setAttribute('aria-checked', 'false');
      }
    });

    if (submitBtn) submitBtn.disabled = false;
    if (hint) hint.textContent = `${rating} star${rating > 1 ? 's' : ''} selected`;
  },

  previewStarRating(rating) {
    const starButtons = document.querySelectorAll('#ratingModal .star-btn');
    starButtons.forEach(btn => {
      const btnRating = parseInt(btn.dataset.rating, 10);
      if (btnRating <= rating) {
        btn.classList.add('preview');
      } else {
        btn.classList.remove('preview');
      }
    });
  },

  clearStarRatingPreview() {
    const starButtons = document.querySelectorAll('#ratingModal .star-btn');
    starButtons.forEach(btn => {
      btn.classList.remove('preview');
    });
  },

  async submitRating() {
    if (!this.currentConversationId || !this.selectedRating) return;

    const submitBtn = document.getElementById('submitRatingBtn');
    const conversationId = this.currentConversationId;

    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = 'Submitting...';
    }

    try {
      const result = await this.submitConversationRating(conversationId, this.selectedRating);
      if (result) {
        this.conversationRatingCache[conversationId] = { rated: true, rating: this.selectedRating };
        this.showToast('Thank you for your rating!', 'success');
        this.closeRatingModal();
        if (this.pendingNavigation) {
          this.navigateToMainWebsite();
        }
      }
    } catch (error) {
      console.error('Failed to submit rating:', error);
      const errorMessage = error.message || 'Failed to submit rating. Please try again.';

      if (errorMessage.includes('already rated') || errorMessage.includes('409')) {
        this.conversationRatingCache[conversationId] = { rated: true };
        this.showToast('Conversation already rated.', 'info');
        this.closeRatingModal();
        if (this.pendingNavigation) {
          this.navigateToMainWebsite();
        }
      } else {
        this.showToast(errorMessage, 'error');
        if (submitBtn) {
          submitBtn.disabled = false;
          submitBtn.textContent = 'Submit';
        }
      }
    } finally {
      this.ratingInProgress = false;
    }
  },

  async skipRating() {
    if (!this.currentConversationId) return;

    const skipBtn = document.getElementById('skipRatingBtn');
    const conversationId = this.currentConversationId;

    if (skipBtn) {
      skipBtn.disabled = true;
      skipBtn.textContent = 'Skipping...';
    }

    try {
      await this.dismissConversationRating(conversationId);
      this.conversationRatingCache[conversationId] = { rated: true, dismissed: true };
      this.closeRatingModal();
      if (this.pendingNavigation) {
        this.navigateToMainWebsite();
      }
    } catch (error) {
      console.error('Failed to dismiss rating:', error);
      this.showToast(error.message || 'Failed to skip rating. Please try again.', 'error');
      if (skipBtn) {
        skipBtn.disabled = false;
        skipBtn.textContent = 'Skip';
      }
    } finally {
      this.ratingInProgress = false;
    }
  },

  async checkAndShowRatingPrompt() {
    if (!this.currentConversationId || this.ratingModalShown) return;

    const status = await this.getConversationRatingStatus(this.currentConversationId);
    if (!status.rated) {
      this.openRatingModal();
    }
  },

  /**
   * Centralized function to handle end chat and rating flow.
   * Used by both End Chat button and MediTrust logo click.
   * Checks rating status first, only opens modal if not rated, then redirects to index.html after submit/skip.
   */
  async endChatAndRate() {
    if (!this.currentConversationId) return;
    if (this.ratingInProgress || this.pendingNavigation) return;

    const status = await this.getConversationRatingStatus(this.currentConversationId);
    if (status.rated) {
      this.navigateToMainWebsite();
      return;
    }

    this.ratingInProgress = true;
    this.pendingNavigation = true;
    this.openRatingModal();
  },

  /**
   * Handle MediTrust logo click - always open rating modal then redirect.
   */
  async handleBrandLogoClick(e) {
    if (!this.currentConversationId) {
      // No active conversation, allow normal navigation to index.html
      return;
    }

    // Prevent default navigation
    e.preventDefault();

    if (this.ratingInProgress || this.pendingNavigation) {
      // Already handling a rating flow, ignore duplicate clicks
      return;
    }

    await this.endChatAndRate();
  },

  /**
   * Navigate to main MediTrust website (index.html).
   */
  navigateToMainWebsite() {
    window.location.href = 'index.html';
  },

  handleBeforeUnload(e) {
    if (this.currentConversationId && !this.ratingModalShown) {
      this.checkAndShowRatingPrompt();
      if (this.ratingModalShown) {
        e.preventDefault();
        e.returnValue = '';
      }
    }
  },

  handlePopState(e) {
    if (this.currentConversationId && !this.ratingModalShown) {
      this.checkAndShowRatingPrompt();
    }
  },

  showToast(message, type = 'info') {
    let container = document.querySelector('.toast-container');
    if (!container) {
      container = document.createElement('div');
      container.className = 'toast-container';
      document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;

    let iconSvg = '';
    if (type === 'success') {
      iconSvg = '<svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"></path></svg>';
    } else if (type === 'warning') {
      iconSvg = '<svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path></svg>';
    } else if (type === 'error') {
      iconSvg = '<svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"></path></svg>';
    } else {
      iconSvg = '<svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>';
    }

    toast.innerHTML = `${iconSvg}<span>${message}</span>`;
    container.appendChild(toast);

    requestAnimationFrame(() => {
      toast.classList.add('show');
    });

    setTimeout(() => {
      toast.classList.remove('show');
      setTimeout(() => {
        if (toast.parentElement) {
          toast.remove();
        }
      }, 300);
    }, 4000);
  },

  showConversationsLoading() {
    const list = document.getElementById('conversationList');
    const empty = document.getElementById('conversationEmpty');
    if (list) list.innerHTML = '';
    if (empty) empty.classList.add('hidden');
  },

  showConversationsError() {
    const list = document.getElementById('conversationList');
    const empty = document.getElementById('conversationEmpty');
    if (list) list.innerHTML = '';
    if (empty) {
      empty.classList.remove('hidden');
      empty.innerHTML = `
        <svg width="48" height="48" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path></svg>
        <p>Failed to load conversations</p>
        <span>Check your connection and try again</span>
      `;
    }
  },

  showMessagesLoading() {
    const container = document.getElementById('chatMessages');
    if (container) {
      container.innerHTML = `
        <div class="message message-assistant loading-placeholder">
          <div class="message-avatar">AI</div>
          <div class="message-content">
            <div class="message-bubble typing-indicator">
              <span></span><span></span><span></span>
            </div>
          </div>
        </div>
      `;
    }
  },

  showMessagesError(message) {
    const container = document.getElementById('chatMessages');
    if (container) {
      container.innerHTML = `
        <div class="message message-assistant message-error">
          <div class="message-avatar">AI</div>
          <div class="message-content">
            <div class="message-bubble">${this.escapeHtml(message)}</div>
          </div>
        </div>
      `;
    }
  },

  showChatWindow() {
    const welcome = document.getElementById('chatWelcome');
    const messages = document.getElementById('chatMessages');
    const input = document.getElementById('chatInput');

    if (welcome) welcome.classList.add('hidden');
    if (messages) messages.classList.remove('hidden');
    if (input) input.focus();
  },

  hideChatWindow() {
    const welcome = document.getElementById('chatWelcome');
    const messages = document.getElementById('chatMessages');

    if (welcome) welcome.classList.remove('hidden');
    if (messages) messages.classList.add('hidden');
  },

  showTypingIndicator() {
    const container = document.getElementById('chatMessages');
    if (!container) return;

    const typing = document.createElement('div');
    typing.className = 'message message-assistant typing-indicator-container';
    typing.id = 'typingIndicator';
    typing.innerHTML = `
      <div class="message-avatar">AI</div>
      <div class="message-content">
        <div class="message-bubble typing-indicator">
          <span></span>
          <span></span>
          <span></span>
        </div>
      </div>
    `;

    container.appendChild(typing);
    this.scrollToBottom();
  },

  hideTypingIndicator() {
    const typing = document.getElementById('typingIndicator');
    if (typing) typing.remove();
  },

  setInputDisabled(disabled) {
    const input = document.getElementById('chatInput');
    const sendBtn = document.getElementById('chatSendBtn');
    if (input) input.disabled = disabled;
    if (sendBtn) sendBtn.disabled = disabled;
    this.isLoading = disabled;
  },

  handleKeydown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      const form = document.getElementById('chatForm');
      if (form) {
        form.dispatchEvent(new Event('submit'));
      }
    }
  },

  autoResizeTextarea(textarea) {
    textarea.style.height = 'auto';
    textarea.style.height = Math.min(textarea.scrollHeight, 160) + 'px';
  },

  updateSendButtonState(textarea, sendBtn) {
    if (!textarea || !sendBtn) return;
    const hasContent = textarea.value.trim().length > 0;
    sendBtn.disabled = hasContent ? false : true;
  },

  openNewChatModal() {
    const modal = document.getElementById('newChatModal');
    if (modal) {
      modal.classList.add('active');
      modal.setAttribute('aria-hidden', 'false');
      document.body.style.overflow = 'hidden';
    }
  },

  closeNewChatModal() {
    const modal = document.getElementById('newChatModal');
    if (modal) {
      modal.classList.remove('active');
      modal.setAttribute('aria-hidden', 'true');
      document.body.style.overflow = '';
    }
  },

  confirmNewChat() {
    this.closeNewChatModal();
    this.startNewConversation();
  },

  updateUserDisplay(user) {
    if (!user) return;
    const avatar = document.getElementById('userAvatar');
    const name = document.getElementById('userName');
    const dropdownAvatar = document.getElementById('dropdownAvatar');
    const dropdownName = document.getElementById('dropdownUserName');
    const dropdownRole = document.getElementById('dropdownUserRole');

    const shownName = user.full_name || user.email || 'User';
    const initials = shownName.charAt(0).toUpperCase();
    const roleLabel = user.role ? user.role.charAt(0).toUpperCase() + user.role.slice(1) : 'User';

    if (avatar) avatar.textContent = initials;
    if (name) name.textContent = shownName;
    if (dropdownAvatar) dropdownAvatar.textContent = initials;
    if (dropdownName) dropdownName.textContent = shownName;
    if (dropdownRole) dropdownRole.textContent = roleLabel;
  },

  scrollToBottom() {
    const container = document.getElementById('chatMessages');
    if (container) {
      container.scrollTop = container.scrollHeight;
    }
  },

  formatTime(isoString) {
    if (!isoString) return 'Unknown time';
    const date = new Date(isoString);
    if (isNaN(date.getTime())) return 'Invalid time';

    const now = new Date();
    const diffMs = now - date;
    const diffMins = Math.floor(diffMs / 60000);
    const diffHours = Math.floor(diffMs / 3600000);

    if (diffMins < 1) return 'Just now';
    if (diffMins < 60) return `${diffMins}m ago`;
    if (diffHours < 24) return `${diffHours}h ago`;

    // Check if it's yesterday (calendar day comparison)
    const yesterday = new Date(now);
    yesterday.setDate(yesterday.getDate() - 1);
    if (date.toDateString() === yesterday.toDateString()) {
      return 'Yesterday';
    }

    // Older: use local calendar date format (e.g., "13 Nov 2026")
    return date.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
  },

  escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  },

  getAuthHeader() {
    // Use the auth module's function to get the correct token
    if (typeof window.getValidAuthHeader === 'function') {
      return window.getValidAuthHeader();
    }
    // Fallback
    const token = localStorage.getItem('meditrust_patient_token') || localStorage.getItem('meditrust_admin_token');
    return token ? { 'Authorization': `Bearer ${token}` } : {};
  }
};

// Export for global access
window.ChatApp = ChatApp;
