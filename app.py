from st_pages import Page, show_pages, add_page_title

from UI.css import apply_css

apply_css()

show_pages(
    [   
        Page("pages/gh_display.py", "Database Management", "🗃️"),
        Page("pages/gh_files.py", "Ingestion", ""),
        Page("pages/gh_api.py", "API", ""),
    ]
)

