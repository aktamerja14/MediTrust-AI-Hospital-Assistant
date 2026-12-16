document.addEventListener('DOMContentLoaded', () => {
  initChatbotWidget();
});

function initChatbotWidget() {
  const widget = document.getElementById('chatbotWidget');
  const toggle = document.getElementById('chatbotToggle');
  const popup = document.getElementById('chatbotPopup');
  const closeBtn = document.getElementById('chatbotPopupClose');
  const startChatBtn = document.getElementById('chatbotStartChat');

  function navigateToChat() {
    if (window.isAuthenticatedAny && window.isAuthenticatedAny()) {
      window.location.href = 'chat.html';
    } else {
      window.location.href = 'login.html?redirect=chat.html';
    }
  }

  if (!widget || !toggle || !popup || !closeBtn || !startChatBtn) return;

  function openPopup() {
    popup.classList.remove('hidden');
    toggle.setAttribute('aria-expanded', 'true');
    toggle.querySelector('.chatbot-icon-open').classList.add('hidden');
    toggle.querySelector('.chatbot-icon-close').classList.remove('hidden');
  }

  function closePopup() {
    popup.classList.add('hidden');
    toggle.setAttribute('aria-expanded', 'false');
    toggle.querySelector('.chatbot-icon-open').classList.remove('hidden');
    toggle.querySelector('.chatbot-icon-close').classList.add('hidden');
  }

  toggle.addEventListener('click', (e) => {
    e.stopPropagation();
    if (popup.classList.contains('hidden')) {
      openPopup();
    } else {
      closePopup();
    }
  });

  closeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    closePopup();
  });

  startChatBtn.addEventListener('click', navigateToChat);

  // Close on outside click
  document.addEventListener('click', (e) => {
    if (!widget.contains(e.target)) {
      closePopup();
    }
  });

  // Close on Escape
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closePopup();
    }
  });
}
