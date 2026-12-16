/**
 * MediTrust Hospital Website - Phase 1 JavaScript
 * Pure Vanilla JavaScript (Zero external dependencies)
 * Features:
 * - Responsive Navbar & Mobile Drawer
 * - Scrollspy & Sticky Header
 * - Doctor Specialty Filter & Pre-select Booking
 * - Form Validation (Appointment & Contact)
 * - Appointment Confirmation Modal & Demo Auth Modals
 * - Toast Notification System
 */

document.addEventListener('DOMContentLoaded', () => {
  initStickyHeader();
  initMobileMenu();
  initScrollSpy();
  loadDoctorsFromAPI(); // This will initialize filters and dept sync after loading
  initAppointmentBooking();
  initContactForm();
  initDateConstraints();
  initPlaceholderLinks();
  initDepartmentLinks();
  handlePreselectedDoctor(); // Handle doctor selection from chat
  // Auth modals are now initialized by auth.js initMainWebsiteAuth()
});

/* Scroll to a section: through Lenis when home.js started it, natively otherwise. */
function scrollToSection(el) {
  if (!el) return;
  if (window.lenis) window.lenis.scrollTo(el, { offset: -76 });
  else el.scrollIntoView({ behavior: 'smooth' });
}

/* ==========================================================================
   1. Sticky Header & Back-to-top / Shadow Effect
   ========================================================================== */
function initStickyHeader() {
  const header = document.querySelector('.site-header');
  if (!header) return;

  window.addEventListener('scroll', () => {
    if (window.scrollY > 40) {
      header.classList.add('scrolled');
    } else {
      header.classList.remove('scrolled');
    }
  });
}

/* ==========================================================================
   2. Mobile Drawer Navigation
   ========================================================================== */
function initMobileMenu() {
  // auth.js rebuilds the navbar and calls this again. Bind once and look the
  // elements up at event time, so a re-rendered toggle keeps working and stale
  // handlers can't close a menu the new button just opened.
  if (initMobileMenu.bound) return;
  initMobileMenu.bound = true;

  const els = () => [document.getElementById('mobileMenuToggle'), document.getElementById('navMenu')];

  function setOpen(open) {
    const [toggleBtn, navMenu] = els();
    if (!toggleBtn || !navMenu) return;
    navMenu.classList.toggle('active', open);
    toggleBtn.classList.toggle('active', open);
    toggleBtn.setAttribute('aria-expanded', String(open));
  }

  document.addEventListener('click', (e) => {
    const [toggleBtn, navMenu] = els();
    if (!toggleBtn || !navMenu) return;
    if (toggleBtn.contains(e.target)) setOpen(!navMenu.classList.contains('active'));
    else if (e.target.closest('.nav-link') || !navMenu.contains(e.target)) setOpen(false);
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') setOpen(false);
  });
}

/* ==========================================================================
   3. Scroll Spy (Active Navigation Indicator)
   ========================================================================== */
function initScrollSpy() {
  const sections = document.querySelectorAll('section[id]');
  const navLinks = document.querySelectorAll('.nav-menu .nav-link');

  if (!sections.length || !navLinks.length) return;

  window.addEventListener('scroll', () => {
    let current = '';
    const scrollPosition = window.scrollY + 120;

    sections.forEach(section => {
      const sectionTop = section.offsetTop;
      const sectionHeight = section.offsetHeight;
      if (scrollPosition >= sectionTop && scrollPosition < sectionTop + sectionHeight) {
        current = section.getAttribute('id');
      }
    });

    navLinks.forEach(link => {
      link.classList.remove('active');
      const href = link.getAttribute('href');
      if (href === `#${current}`) {
        link.classList.add('active');
      }
    });
  });
}

/* ==========================================================================
   4. Doctor Specialty Filter & Quick Booking Sync (API-driven)
   ========================================================================== */
let allDoctors = [];

function getStaticBaseUrl() {
  const apiBase = window.API_BASE || '';
  if (apiBase.includes('/api/')) {
    return apiBase.substring(0, apiBase.indexOf('/api/'));
  }
  return '';
}

function getDoctorPhotoUrl(photoPath) {
  const staticBase = getStaticBaseUrl();
  if (photoPath.startsWith('doctor_photos/')) {
    return `${staticBase}/${photoPath}`;
  }
  if (photoPath.startsWith('/')) {
    return `${staticBase}${photoPath}`;
  }
  return `${staticBase}/doctor_photos/${photoPath}`;
}

async function loadDoctorsFromAPI() {
  const grid = document.getElementById('doctors-grid');
  if (!grid) return;

  try {
    grid.innerHTML = '<div class="loading-doctors">Loading doctors...</div>';

    const response = await fetch(`${window.API_BASE || ''}/doctors/public`);

    if (!response.ok) {
      throw new Error('Failed to load doctors');
    }

    const data = await response.json();
    allDoctors = data.doctors || [];
    renderDoctorCards(allDoctors);
    initDoctorFilters();
    initDepartmentDoctorSync();
  } catch (error) {
    console.error('Failed to load doctors:', error);
    grid.innerHTML = '<div class="error-message">Failed to load doctors. Please try again later.</div>';
  }
}

function renderDoctorCards(doctors) {
  const grid = document.getElementById('doctors-grid');
  if (!grid) return;

  if (doctors.length === 0) {
    grid.innerHTML = '<div class="no-doctors">No doctors available</div>';
    return;
  }

  grid.innerHTML = doctors.map(doctor => {
    const specialtyKey = getSpecialtyKey(doctor.specialization);
    const photoUrl = esc(getDoctorPhotoUrl(doctor.photo_path));
    const name = esc(doctor.name);
    return `
      <article class="doctor-card" data-specialty="${specialtyKey}" data-doctor-id="${esc(doctor.doctor_id)}">
        <div class="doctor-top">
          <div class="doctor-photo">
            <img src="${photoUrl}" alt="Portrait of ${name}" width="88" height="88" loading="lazy" onerror="this.style.display='none'; this.nextElementSibling.style.display='block';">
            <svg class="fallback-avatar" width="40" height="40" fill="none" stroke="currentColor" viewBox="0 0 24 24" style="display:none;" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z"></path></svg>
          </div>
          <div class="doctor-id">
            <span class="doctor-specialty">${esc(doctor.specialization.split('(')[0].trim())}</span>
            <h3 class="doctor-name">${name} <span class="demo-tag">Demo</span></h3>
            <p class="doctor-qualification">${esc(doctor.qualifications)}</p>
          </div>
        </div>
        <dl class="doctor-meta">
          <div><dt>Experience</dt><dd>${esc(doctor.experience_years)}+ years</dd></div>
          <div><dt>OPD timings</dt><dd>${esc(doctor.available_from)} - ${esc(doctor.available_to)}</dd></div>
          <div><dt>Phone</dt><dd>${esc(doctor.phone)}</dd></div>
        </dl>
        <button type="button" class="btn btn-primary btn-sm btn-doctor-book" data-doctor="${name}" data-department="${specialtyKey}" data-doctor-id="${esc(doctor.doctor_id)}">
          Book consultation
        </button>
      </article>
    `;
  }).join('');

  // Re-bind booking buttons
  bindDoctorBookingButtons();
  document.dispatchEvent(new CustomEvent('doctors:rendered'));
}

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function getSpecialtyKey(specialization) {
  const spec = specialization.toLowerCase();
  if (spec.includes('cardio')) return 'cardiology';
  if (spec.includes('neuro')) return 'neurology';
  if (spec.includes('derma') || spec.includes('skin') || spec.includes('hair') || spec.includes('nail')) return 'dermatology';
  if (spec.includes('ortho') || spec.includes('bone') || spec.includes('joint')) return 'orthopedics';
  if (spec.includes('gyne') || spec.includes('women') || spec.includes('pregnan')) return 'gynecology';
  if (spec.includes('general') || spec.includes('physician')) return 'medicine';
  return 'general';
}

function initDoctorFilters() {
  const filterBtns = document.querySelectorAll('.filter-btn');
  const doctorCards = document.querySelectorAll('.doctor-card');  // rendered once; filtering only toggles .hidden

  if (!filterBtns.length || !doctorCards.length) return;

  filterBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      filterBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');

      const filterValue = btn.getAttribute('data-filter');

      doctorCards.forEach(card => {
        const specialty = card.getAttribute('data-specialty');
        if (filterValue === 'all' || specialty === filterValue) {
          card.classList.remove('hidden');
        } else {
          card.classList.add('hidden');
        }
      });
      document.dispatchEvent(new CustomEvent('doctors:filtered'));
    });
  });

  bindDoctorBookingButtons();
}

function bindDoctorBookingButtons() {
  const doctorBookingBtns = document.querySelectorAll('.btn-doctor-book');
  doctorBookingBtns.forEach(btn => {
    // Remove existing listener by cloning
    const newBtn = btn.cloneNode(true);
    btn.parentNode.replaceChild(newBtn, btn);

    newBtn.addEventListener('click', (e) => {
      e.preventDefault();
      const doctorName = newBtn.getAttribute('data-doctor');
      const department = newBtn.getAttribute('data-department');
      const doctorId = newBtn.getAttribute('data-doctor-id');

      const deptSelect = document.getElementById('appointmentDept');
      const docSelect = document.getElementById('appointmentDoctor');

      if (deptSelect && department) {
        deptSelect.value = department;
        populateDoctorsByDepartment(department, doctorName);
      }

      // Also pre-select the specific doctor if we have the ID
      if (docSelect && doctorId) {
        // The populateDoctorsByDepartment will handle selection by name
        const doctor = allDoctors.find(d => d.doctor_id === doctorId);
        if (doctor) {
          // Trigger change to update doctor dropdown
          setTimeout(() => {
            docSelect.value = doctor.name;
          }, 0);
        }
      }

      const appointmentSection = document.getElementById('appointment');
      if (appointmentSection) {
        scrollToSection(appointmentSection);
        showToast(`Selected ${doctorName} for appointment`, 'info');
      }
    });
  });
}

/* ==========================================================================
   5. Department & Doctor Dynamic Selection Sync (from API)
   ========================================================================== */
function populateDoctorsByDepartment(departmentKey, preselectedDoctor = '') {
  const doctorSelect = document.getElementById('appointmentDoctor');
  if (!doctorSelect) return;

  doctorSelect.innerHTML = '<option value="">Select Doctor (Optional / Any Available)</option>';

  // Filter doctors from API data by specialization
  const matchingDoctors = allDoctors.filter(doc => {
    const specKey = getSpecialtyKey(doc.specialization);
    return specKey === departmentKey;
  });

  matchingDoctors.forEach(doc => {
    const option = document.createElement('option');
    option.value = doc.name;
    option.textContent = `${doc.name} (${doc.qualifications})`;
    if (preselectedDoctor && doc.name.toLowerCase().includes(preselectedDoctor.toLowerCase())) {
      option.selected = true;
    }
    doctorSelect.appendChild(option);
  });
}

function initDepartmentDoctorSync() {
  const deptSelect = document.getElementById('appointmentDept');
  if (!deptSelect) return;

  deptSelect.addEventListener('change', (e) => {
    populateDoctorsByDepartment(e.target.value);
  });
}

/* Department rows: "Book" preselects that department in the appointment form */
function initDepartmentLinks() {
  document.querySelectorAll('.dept-link[data-dept]').forEach(link => {
    link.addEventListener('click', () => {
      const deptSelect = document.getElementById('appointmentDept');
      if (!deptSelect) return;
      deptSelect.value = link.dataset.dept;
      populateDoctorsByDepartment(link.dataset.dept);
    });
  });
}

/* ==========================================================================
   5b. Handle Pre-selected Doctor from Chat
   ========================================================================== */
function handlePreselectedDoctor() {
  const stored = sessionStorage.getItem('preselectedDoctor');
  if (!stored) return;

  try {
    const data = JSON.parse(stored);
    const { name, doctorId, department } = data;

    const deptSelect = document.getElementById('appointmentDept');
    const docSelect = document.getElementById('appointmentDoctor');

    if (deptSelect && department) {
      deptSelect.value = department;
      populateDoctorsByDepartment(department, name);
    }

    // Also pre-select the specific doctor if we have the ID
    if (docSelect && doctorId) {
      const doctor = allDoctors.find(d => d.doctor_id === doctorId);
      if (doctor) {
        setTimeout(() => {
          docSelect.value = doctor.name;
        }, 0);
      }
    }

    // Scroll to appointment section
    const appointmentSection = document.getElementById('appointment');
    if (appointmentSection) {
      scrollToSection(appointmentSection);
      showToast(`Pre-selected ${name} for appointment`, 'info');
    }

    // Clear the stored data
    sessionStorage.removeItem('preselectedDoctor');
  } catch (error) {
    console.error('Failed to handle preselected doctor:', error);
  }
}

/* ==========================================================================
   6. Date Picker Constraints (Prevent Past Dates)
   ========================================================================== */
function initDateConstraints() {
  const dateInput = document.getElementById('appointmentDate');
  if (!dateInput) return;

  const today = new Date();
  const year = today.getFullYear();
  const month = String(today.getMonth() + 1).padStart(2, '0');
  const day = String(today.getDate()).padStart(2, '0');

  // Set min date attribute to today
  dateInput.setAttribute('min', `${year}-${month}-${day}`);
}

/* ==========================================================================
   7. Appointment Booking Form Validation & Pass Modal
   ========================================================================== */
function initAppointmentBooking() {
  const form = document.getElementById('appointmentForm');
  if (!form) return;

  form.addEventListener('submit', (e) => {
    e.preventDefault();

    let isValid = true;

    // Field references
    const nameInput = document.getElementById('appointmentName');
    const emailInput = document.getElementById('appointmentEmail');
    const phoneInput = document.getElementById('appointmentPhone');
    const deptInput = document.getElementById('appointmentDept');
    const doctorInput = document.getElementById('appointmentDoctor');
    const dateInput = document.getElementById('appointmentDate');
    const timeInput = document.getElementById('appointmentTime');
    const notesInput = document.getElementById('appointmentNotes');

    // Validation 1: Patient Name
    if (!nameInput.value.trim() || nameInput.value.trim().length < 3) {
      markInvalid(nameInput, 'Please enter a valid patient name (at least 3 characters)');
      isValid = false;
    } else {
      markValid(nameInput);
    }

    // Validation 2: Email
    if (!validateEmail(emailInput.value.trim())) {
      markInvalid(emailInput, 'Please enter a valid email address');
      isValid = false;
    } else {
      markValid(emailInput);
    }

    // Validation 3: Phone
    const cleanPhone = phoneInput.value.replace(/\D/g, '');
    if (cleanPhone.length < 10) {
      markInvalid(phoneInput, 'Please enter a valid phone number (at least 10 digits)');
      isValid = false;
    } else {
      markValid(phoneInput);
    }

    // Validation 4: Department
    if (!deptInput.value) {
      markInvalid(deptInput, 'Please select a medical department');
      isValid = false;
    } else {
      markValid(deptInput);
    }

    // Validation 5: Date
    if (!dateInput.value) {
      markInvalid(dateInput, 'Please select a preferred appointment date');
      isValid = false;
    } else {
      markValid(dateInput);
    }

    // Validation 6: Time slot
    if (!timeInput.value) {
      markInvalid(timeInput, 'Please select a preferred time slot');
      isValid = false;
    } else {
      markValid(timeInput);
    }

    if (!isValid) {
      showToast('Please correct the highlighted fields before booking.', 'warning');
      return;
    }

    // Create Appointment Summary Pass in Confirmation Modal
    const appointmentPassId = `MDT-${new Date().getFullYear()}-${Math.floor(1000 + Math.random() * 9000)}`;
    const doctorDisplay = doctorInput.value ? doctorInput.value : 'First Available Specialist';
    const deptDisplay = deptInput.options[deptInput.selectedIndex].text;

    document.getElementById('passToken').textContent = appointmentPassId;
    document.getElementById('passPatient').textContent = nameInput.value.trim();
    document.getElementById('passDepartment').textContent = deptDisplay;
    document.getElementById('passDoctor').textContent = doctorDisplay;
    document.getElementById('passDateTime').textContent = `${dateInput.value} at ${timeInput.value}`;

    // Open Confirmation Modal
    openModal('appointmentConfirmationModal');

    // Reset Form
    form.reset();
    populateDoctorsByDepartment('');
    showToast('Appointment request created (Demo Mode)', 'success');
  });

  // Real-time error clearance on input
  const inputs = form.querySelectorAll('.form-control');
  inputs.forEach(input => {
    input.addEventListener('input', () => {
      markValid(input);
    });
  });
}

/* ==========================================================================
   8. Contact Form Handling & Validation
   ========================================================================== */
function initContactForm() {
  const form = document.getElementById('contactInquiryForm');
  if (!form) return;

  form.addEventListener('submit', (e) => {
    e.preventDefault();

    let isValid = true;
    const name = document.getElementById('contactName');
    const email = document.getElementById('contactEmail');
    const subject = document.getElementById('contactSubject');
    const message = document.getElementById('contactMessage');

    if (!name.value.trim() || name.value.trim().length < 2) {
      markInvalid(name, 'Please enter your full name');
      isValid = false;
    } else {
      markValid(name);
    }

    if (!validateEmail(email.value.trim())) {
      markInvalid(email, 'Please enter a valid email address');
      isValid = false;
    } else {
      markValid(email);
    }

    if (!subject.value.trim()) {
      markInvalid(subject, 'Please specify a subject');
      isValid = false;
    } else {
      markValid(subject);
    }

    if (!message.value.trim() || message.value.trim().length < 10) {
      markInvalid(message, 'Please enter a message of at least 10 characters');
      isValid = false;
    } else {
      markValid(message);
    }

    if (!isValid) {
      showToast('Please complete all contact inquiry fields.', 'warning');
      return;
    }

    form.reset();
    showToast('Thank you! Your inquiry has been sent (Demo mode).', 'success');
  });

  const inputs = form.querySelectorAll('.form-control');
  inputs.forEach(input => {
    input.addEventListener('input', () => {
      markValid(input);
    });
  });
}

/* ==========================================================================
   9. Authentication Modals (Login & Sign Up Demo)
   ========================================================================== */
function initAuthModals() {
  const loginBtns = document.querySelectorAll('.btn-open-login');
  const signupBtns = document.querySelectorAll('.btn-open-signup');
  const closeBtns = document.querySelectorAll('.modal-close-btn, .modal-close-btn-action');
  const overlays = document.querySelectorAll('.modal-overlay');

  // Open Login Modal
  loginBtns.forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      closeAllModals();
      openModal('loginModal');
    });
  });

  // Open Sign Up Modal
  signupBtns.forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      closeAllModals();
      openModal('signupModal');
    });
  });

  // Modal switcher links
  const switchToSignup = document.getElementById('switchToSignup');
  const switchToLogin = document.getElementById('switchToLogin');

  if (switchToSignup) {
    switchToSignup.addEventListener('click', (e) => {
      e.preventDefault();
      closeAllModals();
      openModal('signupModal');
    });
  }

  if (switchToLogin) {
    switchToLogin.addEventListener('click', (e) => {
      e.preventDefault();
      closeAllModals();
      openModal('loginModal');
    });
  }

  // Close modals
  closeBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      closeAllModals();
    });
  });

  overlays.forEach(overlay => {
    overlay.addEventListener('click', (e) => {
      if (e.target === overlay) {
        closeAllModals();
      }
    });
  });

  // Close with Escape key
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeAllModals();
    }
  });

  // Note: Login/Signup form handlers are now in auth.js for real API integration.
  // The modal forms on index.html use the same IDs but are handled separately.
  // If modal forms exist on this page, they will be handled by auth.js when loaded.
}

/* ==========================================================================
   Helper Functions (Validation, Modal, Toast)
   ========================================================================== */
function validateEmail(email) {
  const re = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
  return re.test(email);
}

function markInvalid(inputElement, errorMessage) {
  inputElement.classList.add('is-invalid');
  const parent = inputElement.parentElement;
  let feedback = parent.querySelector('.error-feedback');
  if (!feedback) {
    feedback = document.createElement('div');
    feedback.className = 'error-feedback';
    parent.appendChild(feedback);
  }
  feedback.textContent = errorMessage;
  feedback.style.display = 'block';
}

function markValid(inputElement) {
  inputElement.classList.remove('is-invalid');
  const parent = inputElement.parentElement;
  const feedback = parent.querySelector('.error-feedback');
  if (feedback) {
    feedback.style.display = 'none';
  }
}

function openModal(modalId) {
  const modal = document.getElementById(modalId);
  if (modal) {
    modal.classList.add('active');
    document.body.style.overflow = 'hidden';
  }
}

function closeAllModals() {
  const activeModals = document.querySelectorAll('.modal-overlay.active');
  activeModals.forEach(m => m.classList.remove('active'));
  document.body.style.overflow = '';
}

function showToast(message, type = 'info') {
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
    iconSvg = '<svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path></svg>';
  } else {
    iconSvg = '<svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>';
  }

  toast.innerHTML = `${iconSvg}<span>${message}</span>`;
  container.appendChild(toast);

  // Trigger animation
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
}

/* ==========================================================================
   Handle Footer & Header Placeholder Links
   ========================================================================== */
function initPlaceholderLinks() {
  const placeholderLinks = document.querySelectorAll('a[href="#"]');
  placeholderLinks.forEach(link => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      showToast('MediTrust Demo: Link will be enabled in production.', 'info');
    });
  });
}

// Export functions for auth.js to use
window.initAuthModals = initAuthModals;
window.initMobileMenu = initMobileMenu;
window.openModal = openModal;
window.closeAllModals = closeAllModals;
window.showToast = showToast;

