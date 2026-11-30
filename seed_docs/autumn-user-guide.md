# Autumn User Guide

Autumn is a conversational assistant that answers questions about your own documents. Every answer is grounded in passages retrieved from your library and comes with numbered citations you can click to read the exact source text.

## Getting started

Open Autumn in your browser and you will land on a new chat. The sample documents are already in your library, so you can start chatting straight away — try asking about the science of fall foliage or about the sample company's policies.

Your library and your chats are private to your browser. Autumn creates an anonymous workspace for you the first time you visit; nobody else can see the files you upload or the conversations you have.

## Uploading documents

Click **Upload** in the library panel, or simply drag files anywhere onto the window. Autumn accepts PDF, Word (DOCX), Markdown, plain text, HTML, CSV and JSON files up to 10 MB each. Scanned PDFs that contain only images need to be run through OCR first, because Autumn reads the text layer.

When a file is uploaded Autumn extracts its text, splits it into overlapping passages of roughly 900 characters, and indexes every passage for search. Headings are kept with each passage so citations can tell you which section an answer came from. Uploading a file with the same name again replaces the old version.

## Choosing which documents to search

By default Autumn searches every document in your library. To focus a conversation, open the library panel and tick only the documents you want. The selection is saved per conversation, so one chat can be about a contract while another is about a research paper.

## Asking good questions

Specific questions get the best answers. Include the words you expect to appear in the document, such as names, product terms or section titles. Follow-up questions work naturally: after asking about the parental leave policy, you can ask "how do I apply for it?" and Autumn will carry the context forward.

If Autumn says it cannot find the answer, try rephrasing, select more documents, or upload a file that covers the topic. Autumn is designed to say "I don't know" rather than guess.

## Reading citations

Numbers in square brackets, like [1], link an answer to its sources. Click a number or a source card to open the source panel, which shows the full passage with your search terms highlighted, along with the document name, page and section.

## Conversation tools

- **Stop** halts an answer that is still being written; the partial answer is kept.
- **Regenerate** asks Autumn to answer the last question again.
- **Copy** puts an answer on your clipboard as Markdown.
- **Thumbs up / down** records feedback on an answer.
- **Export** downloads the whole conversation, with sources, as a Markdown file.
- **Pin, rename and delete** chats from the sidebar to keep your history tidy.

## Keyboard shortcuts

Press Enter to send and Shift+Enter for a new line. Press Ctrl+K (Cmd+K on Mac) to start a new chat, Ctrl+/ to focus the message box, and Escape to stop an answer or close a panel.

## Privacy and limits

Uploaded files are stored on the server only to answer your questions. On the free hosting tier the server's disk is temporary, so your library and chats may be cleared when the service restarts. Each workspace can hold up to 25 documents, and requests are rate-limited to keep the public demo fast for everyone.
