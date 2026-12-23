-- Disposable local development credentials. The application role owns only its database.
CREATE ROLE tmkai LOGIN PASSWORD 'tmkai' NOSUPERUSER NOCREATEDB NOCREATEROLE;
CREATE DATABASE tmkai OWNER tmkai;
