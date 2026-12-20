# Security policy

Please **do not open public issues for security vulnerabilities**. Report them privately via GitHub's "Report a vulnerability" (Security → Advisories) on this repository. We aim to acknowledge reports within 7 days.

**Deployment note:** Open Enhance has no built-in authentication. If you expose it to the internet, put it behind a reverse proxy with authentication and TLS, and set upload and duration limits (`OE_MAX_UPLOAD_MB`, `OE_MAX_MINUTES`).
