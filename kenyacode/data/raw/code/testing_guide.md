# Testing and Debugging Practices

Unit tests verify individual functions in isolation before modules are integrated.
When debugging a numerical gradient mismatch, inspect each intermediate tensor:
1. Verify forward activation values against a hand-calculated example.
2. Freeze discrete selection indices before running central finite differences.
3. Confirm that accumulated gradients reset cleanly between optimization steps.
4. Check for division by zero or uninitialized padding masks in loss scaling.
