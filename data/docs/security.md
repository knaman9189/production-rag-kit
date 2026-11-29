# Security and SSO

## Single sign-on

SSO with SAML 2.0 is available on the Team and Enterprise plans. Supported identity providers include Okta, Azure AD (Microsoft Entra ID) and Google Workspace. SCIM user provisioning is available on the Enterprise plan only.

## Two-factor authentication

Workspace Owners can require two-factor authentication for all members from Settings > Security. Supported methods are authenticator apps and hardware security keys (WebAuthn). SMS codes are not supported.

## Encryption

All data is encrypted in transit with TLS 1.2 or higher and at rest with AES-256. Enterprise customers can bring their own encryption keys (BYOK) managed in AWS KMS.
