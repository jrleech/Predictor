# Fix for "Too Many Open Files" Error

## Problem Analysis
The application was experiencing a "Too many open files" error due to database connections not being properly closed when exceptions occurred. This is a resource leak issue where file handles accumulate over time and eventually exhaust the system limit.

## Root Causes Found

### 1. **prediction_database.py** - Unclosed connections in exception handlers
The following methods had database connections that weren't closed in error cases:
- `create_user()` - Missing connection close in exception handler
- `set_admin()` - Missing try-finally block
- `reset_user_password()` - Missing try-finally block
- `delete_user()` - Missing try-finally block
- `get_user_predictions_admin()` - Missing try-finally block

### 2. **app.py** - Manual database connections without error handling
Two locations in the admin dashboard where manual connections weren't wrapped with try-finally:
- Line 650: Getting username in predictions view
- Line 785: Getting username in today's predictions view

## Fixes Applied

### Pattern 1: Added try-finally blocks to all exception handlers
```python
# Before (WRONG - connection not closed on exception)
try:
    conn = sqlite3.connect(self.db_path)
    cursor = conn.cursor()
    # ... operations ...
    conn.close()
except Exception as e:
    print(f"Error: {e}")  # Connection left open!

# After (CORRECT - guaranteed connection close)
conn = None
try:
    conn = sqlite3.connect(self.db_path)
    cursor = conn.cursor()
    # ... operations ...
except Exception as e:
    print(f"Error: {e}")
finally:
    if conn:
        conn.close()  # Always closed
```

### Pattern 2: Wrapped manual connections with try-finally
```python
# Before (WRONG - no error handling)
conn = st.session_state.db.db_connection()
cursor = conn.cursor()
cursor.execute('SELECT ...')
result = cursor.fetchone()
conn.close()  # Only closed if no exception

# After (CORRECT)
conn = None
try:
    conn = st.session_state.db.db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT ...')
    result = cursor.fetchone()
finally:
    if conn:
        conn.close()  # Always closed
```

## Files Modified
1. `src/prediction_database.py` - 5 method fixes
2. `app.py` - 2 connection fixes

## Testing
- All syntax errors checked and cleared
- Database initialization verified
- Connection handling now guaranteed even on exceptions

## Prevention
Going forward, always use this pattern for database operations:
```python
conn = None
try:
    conn = sqlite3.connect(db_path)
    # Do work
    conn.commit()
except Exception as e:
    handle_error(e)
finally:
    if conn:
        conn.close()
```

## Deployment
The app should now handle high-concurrency scenarios without resource exhaustion. The fix prevents file handle leaks that were accumulating over time.
