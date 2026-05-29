import imaplib
import email
import os
import re
import requests
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv


load_dotenv()
# --- Configuration ---
# Use imap.gmail.com for Gmail, outlook.office365.com for Outlook, imap.mail.yahoo.com for Yahoo
IMAP_SERVER = "imap.gmail.com" 
SMTP_SERVER = "smtp.gmail.com" # For sending mailto unsubscribes
EMAIL_ACCOUNT = "jasminee.ngx@gmail.com"
APP_PASSWORD = os.getenv("APP_PASSWORD")

def connect_imap():
    """Connect to the IMAP server and log in."""
    print(f"Connecting to {IMAP_SERVER}...")
    mail = imaplib.IMAP4_SSL(IMAP_SERVER)
    mail.login(EMAIL_ACCOUNT, APP_PASSWORD)
    return mail

def get_unsubscribe_links(mail, limit=50):
    """Scan the latest emails for List-Unsubscribe headers."""
    mail.select('inbox')
    
    # Search for all emails (you could narrow this to 'UNSEEN' or specific dates)
    status, messages = mail.search(None, 'ALL')
    mail_ids = messages[0].split()
    
    # Process the most recent emails based on the limit
    recent_ids = mail_ids[-limit:]
    
    unsubscribe_data = set() # Use a set to avoid duplicates from the same sender

    print(f"Scanning the last {limit} emails...")
    for i in recent_ids:
        # Fetch only the headers to save bandwidth and time
        status, msg_data = mail.fetch(i, '(BODY[HEADER])')
        
        for response_part in msg_data:
            if isinstance(response_part, tuple):
                msg = email.message_from_bytes(response_part[1])
                sender = msg.get('From')
                unsub_header = msg.get('List-Unsubscribe')
                
                if unsub_header:
                    # Extract URLs and Mailto links enclosed in < >
                    links = re.findall(r'<(.*?)>', unsub_header)
                    for link in links:
                        unsubscribe_data.add((sender, link))
                        
    return unsubscribe_data

def process_unsubscribes(unsub_data):
    """Execute the unsubscribe actions via HTTP or Mailto."""
    for sender, link in unsub_data:
        print(f"\nAttempting to unsubscribe from: {sender}")
        
        if link.startswith('http'):
            try:
                print(f" -> Sending HTTP POST/GET to: {link}")
                # A simple GET request often works, but some require POST.
                response = requests.get(link, timeout=10)
                if response.status_code == 200:
                    print(" -> [SUCCESS] HTTP Unsubscribe likely successful.")
                else:
                    print(f" -> [FAILED] HTTP Status: {response.status_code}")
            except Exception as e:
                print(f" -> [ERROR] {e}")
                
        elif link.startswith('mailto:'):
            # Parse the mailto address (e.g., mailto:unsubscribe@example.com?subject=unsub)
            mailto_address = link.replace('mailto:', '').split('?')[0]
            print(f" -> Sending unsubscribe email to: {mailto_address}")
            send_mailto_unsubscribe(mailto_address)

def send_mailto_unsubscribe(to_address):
    """Send an email to a mailto unsubscribe address."""
    try:
        msg = EmailMessage()
        msg['Subject'] = 'Unsubscribe'
        msg['From'] = EMAIL_ACCOUNT
        msg['To'] = to_address
        msg.set_content('Please unsubscribe me from this list.')

        with smtplib.SMTP_SSL(SMTP_SERVER, 465) as smtp:
            smtp.login(EMAIL_ACCOUNT, APP_PASSWORD)
            smtp.send_message(msg)
        print(" -> [SUCCESS] Unsubscribe email sent.")
    except Exception as e:
        print(f" -> [ERROR] Could not send email: {e}")

if __name__ == "__main__":
    try:
        mail_client = connect_imap()
        unsub_links = get_unsubscribe_links(mail_client, limit=100)
        
        if not unsub_links:
            print("No unsubscribe headers found in the scanned emails.")
        else:
            print(f"\nFound {len(unsub_links)} unique unsubscribe links.")
            # Uncomment the next line to actually execute the unsubscribes
            # process_unsubscribes(unsub_links)
            
            # For safety, let's just print them first:
            for sender, link in unsub_links:
                print(f"Sender: {sender} | Link: {link}")
                
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if 'mail_client' in locals():
            mail_client.logout()