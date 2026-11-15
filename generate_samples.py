"""Generate two original, fictional PDF fixtures. No employer or private data."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).parent
SAMPLES = {
    'sample_api.pdf': ('Saffron API - Integration Guide', [
        ('Scope', 'Saffron is a fictional service created only for this demonstration. These are invented specifications, not claims about a real product.'),
        ('Request limits', 'The Saffron API allows 240 requests per minute for each workspace. Requests over this limit return HTTP 429.'),
        ('Retry behavior', 'Clients should retry HTTP 429 responses with exponential backoff. Include the original idempotency key when retrying a write request.'),
        ('Authentication', 'API clients use a workspace-scoped bearer token. Never include a token in a public repository or a support ticket.'),
    ]),
    'sample_operations.pdf': ('Saffron Operations - Backup Policy', [
        ('Scope', 'This is an original fictional policy for testing retrieval and generation across multiple PDF documents.'),
        ('Backup retention', 'Saffron backups are retained for 14 days. The operations team runs restore drills every month.'),
        ('Incident response', 'For a failed restore drill, open an incident and notify the on-call engineer. Record the affected backup identifier and the observed error.'),
        ('Data handling', 'The demonstration policy contains no customer records, credentials, personal identifiers or real business data.'),
    ]),
}

if __name__ == '__main__':
    styles = getSampleStyleSheet()
    styles['Title'].textColor = colors.HexColor('#174b45')
    for filename, (title, sections) in SAMPLES.items():
        story = [Paragraph(title, styles['Title']), Spacer(1, 15)]
        for heading, text in sections:
            story.extend([Paragraph(heading, styles['Heading2']), Paragraph(text, styles['BodyText']), Spacer(1, 9)])
        SimpleDocTemplate(str(ROOT / filename), title=title, author='Vinsy Moyya', leftMargin=48, rightMargin=48, topMargin=45, bottomMargin=45).build(story)
        print(filename)
