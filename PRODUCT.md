# Product

<!-- impeccable:product-schema 1 -->

> Written from the repository, not from an interview. Lines marked **(assumption)** are inferred and should be confirmed.

## Platform

web

## Stack
Static HTML, CSS and vanilla JavaScript. No framework, no bundler. GSAP, ScrollTrigger, SplitText and Lenis are loaded from `frontend/vendor/`; Lucide icons ship as the `frontend/img/icons.svg` sprite (`npm run assets` in `frontend/` rebuilds both). FastAPI backend at `API_BASE` in `frontend/js/auth.js`.

## Users
- Patients and the public looking for a doctor, a department, hospital information, or an answer from the AI health assistant. **(assumption)**
- Hospital admin staff who upload documents to the chatbot knowledge base and watch a dashboard (admin pages).

## Product Purpose
MediTrust is a hospital website with a RAG chatbot. Patients browse departments and doctors, request an appointment, and chat with an assistant that answers from the hospital's own documents. Success: a visitor finds the right doctor or answer and books or asks without phoning in.

## Positioning
The assistant answers from the hospital's uploaded documents (FAISS retrieval, with offline evaluation of answer correctness), and doctor profiles come live from the database with real photos.

## Operating Context
- Public homepage is one long page with anchors: home, about, departments, doctors, services, appointment, contact.
- Doctors load from `GET /doctors/public`; the chat page can send a visitor back to the homepage with a preselected doctor (`sessionStorage.preselectedDoctor`).
- Appointment booking and the contact form are client-side demos for now (no persistence).

## Capabilities and Constraints
- Pages: `index`, `login`, `signup`, `chat`, `admin-login`, `admin-dashboard`, `admin-documents`. No separate about/department/doctor-profile pages exist and none are to be invented.
- `auth.js` rebuilds `.nav-actions` (login/signup or user menu); `main.js` owns the doctor render, filters, booking and contact validation. Their ids and classes must keep working.
- All addresses, phone numbers and the email are fictional placeholders, labelled as such on the page.

## Brand Commitments
- Name: MediTrust. Logo is a plain cross mark plus wordmark; no external logo.
- Palette: deep navy, medical blue, white, soft light blue, quiet neutrals. Red only for emergency.

## Evidence on Hand
- Six real doctor portraits in `backend/doctor_photos/` (148–225px wide, so only usable small).
- No hospital interior, facility or building photography, no testimonials, no articles, no verified statistics. Do not fabricate any of these.
- Claims removed from the old homepage because nothing verifies them: NABH/JCI accreditation, ISO 9001, 99.4% recovery rate, 150k+ patients served, <15 min ER response, 100% infection-free. Re-add only with a source.

## Product Principles
1. Trust before polish: no claim the hospital cannot back up.
2. The booking path and the emergency number are always one step away.
3. Medical content is informational; the assistant never reads as a diagnosis.
4. Motion confirms and guides; it never delays a task.
5. Works at 320px and with keyboard and reduced motion.

## Accessibility & Inclusion
Visible focus, labelled controls, semantic headings, `prefers-reduced-motion` respected, touch targets of at least 40px. Target WCAG 2.2 AA. **(assumption)**
