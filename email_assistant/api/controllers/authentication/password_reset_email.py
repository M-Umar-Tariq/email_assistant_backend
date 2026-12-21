"""Branded password-reset email for Smart Mail AI."""

from django.utils.html import escape


def build_password_reset_bodies(*, code: str, recipient_name: str) -> tuple[str, str]:
    """Return (plain_text, html) for the verification email."""
    name = escape(recipient_name.strip() or "there")
    safe_code = escape(code)

    text = f"""Smart Mail AI — Password reset

Hi {recipient_name.strip() or 'there'},

We received a request to reset your Smart Mail AI password.

Your verification code: {code}

Enter this code in the app to choose a new password. The code expires in 15 minutes.

If you did not request this, you can ignore this email.

— Smart Mail AI
"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Reset your Smart Mail AI password</title>
</head>
<body style="margin:0;padding:0;background:#f4f6fb;font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#0f172a;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background:#f4f6fb;padding:32px 16px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" style="max-width:520px;background:#ffffff;border-radius:16px;overflow:hidden;box-shadow:0 8px 30px rgba(16,27,204,0.08);">
          <tr>
            <td style="background:linear-gradient(135deg,#101bcc 0%,#172b87 100%);padding:28px 32px;text-align:center;">
              <div style="font-size:13px;letter-spacing:0.12em;text-transform:uppercase;color:rgba(255,255,255,0.85);font-weight:700;">Smart Mail AI</div>
              <div style="margin-top:8px;font-size:22px;font-weight:800;color:#ffffff;">Password reset</div>
            </td>
          </tr>
          <tr>
            <td style="padding:32px;">
              <p style="margin:0 0 16px;font-size:16px;line-height:1.5;">Hi {name},</p>
              <p style="margin:0 0 20px;font-size:15px;line-height:1.55;color:#334155;">
                Use the verification code below in the app to set a new password. It expires in <strong>15 minutes</strong>.
              </p>
              <div style="text-align:center;margin:28px 0;">
                <div style="display:inline-block;padding:18px 32px;border-radius:12px;background:#eef2ff;border:1px solid #c7d2fe;">
                  <span style="font-size:32px;font-weight:800;letter-spacing:0.35em;color:#101bcc;">{safe_code}</span>
                </div>
              </div>
              <p style="margin:0;font-size:13px;line-height:1.5;color:#64748b;">
                If you did not request a password reset, you can safely ignore this message.
              </p>
            </td>
          </tr>
          <tr>
            <td style="padding:20px 32px;background:#f8fafc;border-top:1px solid #e2e8f0;text-align:center;font-size:12px;color:#94a3b8;">
              Smart Mail AI · Your mail, meetings and next steps
            </td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</body>
</html>"""

    return text, html