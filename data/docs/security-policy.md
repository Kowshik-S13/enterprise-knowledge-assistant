# Northwind Robotics Information Security Policy

Version 3.0 — approved by the CISO, March 2026. Contact: security@northwind.example.

## Data Classification

All company information must be labelled with one of four classes:

| Class        | Examples                                                    | May be shared externally? |
|--------------|-------------------------------------------------------------|---------------------------|
| Public       | Marketing site, published datasheets, press releases        | Yes                       |
| Internal     | Handbook, org charts, internal wiki                         | No                        |
| Confidential | Financial reports before publication, customer contracts    | Only under NDA            |
| Restricted   | Customer PII, credentials, source code, unreleased designs  | Never                     |

## Use of AI Tools

- Approved AI assistants: the internal Knowledge Assistant, GitHub Copilot Enterprise, and Claude
  via the company workspace.
- **Restricted data must never be entered into external AI tools.** Confidential data may be
  used only in approved tools with data-retention controls enabled.
- AI-generated code must be reviewed by a human before merge, like any other code.
- Any AI agent that can take actions outside Northwind systems (sending email, web requests,
  purchases) must require human approval for those actions.

## Accounts and Authentication

- Multi-factor authentication (MFA) is mandatory for all systems; hardware security keys are
  required for administrators.
- Passwords must be at least 14 characters and stored only in the company password manager
  (1Password).
- Access reviews are performed quarterly by system owners.

## Devices

Company laptops must have full-disk encryption, automatic updates and the endpoint protection
agent enabled. Lost or stolen devices must be reported within **1 hour**.

## Incident Reporting

Report suspected security incidents (phishing, malware, data leaks, lost devices) to
security@northwind.example or the #security-incidents Slack channel **within 1 hour** of
discovery. Do not attempt to investigate on your own. Severity 1 incidents page the on-call
security engineer 24/7.

## Vendor Security

New vendors that will process Confidential or Restricted data need a security review (SOC 2
Type II report or equivalent) before contract signature. Reviews take about 10 working days.
