Question: Why should SQL queries use parameterized placeholders instead of string interpolation?
Answer: Parameterized queries separate SQL structure from user input so malicious strings cannot alter the query logic or trigger SQL injection.

Question: How do you fix a memory leak in a React useEffect hook?
Answer: Return a cleanup function from useEffect that clears timers, cancels pending abort controllers, and removes event listeners when the component unmounts.

Question: Why is it unsafe to store secrets in frontend source code?
Answer: Browser bundles are downloaded directly by users, so any key placed in client code can be inspected and abused. Keep secrets in server environment variables.

Question: When should you add a database index?
Answer: Add an index on columns frequently used in WHERE filters, JOIN keys, or ORDER BY clauses once table size makes sequential scans slow.

Question: How do you make an HTTP API endpoint idempotent?
Answer: Ensure repeating the exact same request produces the same server state, or require an idempotency key for creation calls.

Question: What causes an off-by-one error in binary search?
Answer: Mixing inclusive and exclusive loop bounds, such as using high = length without checking low < high versus low <= high.
