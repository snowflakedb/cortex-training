# Cortex Training connection errors

Match the error the user sees (from `cortex-training capacity`, `login`, or a
job) to the first row it fits. Never ask for the token to "check" it. An
`error:` line from a refused request ends with the service's code and message,
such as `(517602): Schema DB.SCHEMA is not found or not authorized`; for a
missing database or schema, a job Experiment the role can't read (including
Snowflake refusing the SQL that reads saved logs), or a rejected PAT, the lines
under it already give the next steps, the same as the TUI shows.

| Error contains | Cause | Fix |
|---|---|---|
| `403` on every call, or "Verify the account name is correct" | The network can't reach the account (a VPN that's off), or the user has no network policy, which a PAT needs | Check the VPN. Otherwise see [Network policy requirement](https://github.com/snowflakedb/cortex-training/blob/main/docs/getting-started/authentication.md#network-policy-requirement) |
| "Programmatic access token is invalid" | The PAT expired, was revoked, or was mistyped | The user creates a new PAT in Snowsight, then runs `cortex-training login` |
| `390190` and "SAML Identity Provider account parameter" | The profile uses SAML browser sign-in and Snowflake rejected the identity-provider request | Verify the account address. For a wizard-created profile, create a new profile with **Browser sign-in (Snowflake OAuth)**, the same flow as `snow auth login` |
| "The requested scope is invalid" and the browser URL includes `offline_access` alongside `refresh_token` | An older Snowflake Python Connector adds a scope that Snowflake OAuth rejects | Press Ctrl+C to stop waiting. Upgrade `snowflake-connector-python` to 4.8.1 or later in the environment that runs `cortex-training`, then retry `cortex-training login NAME` with the saved profile |
| "Cortex Training API is not enabled for this account" or "isn't enabled on account" | Cortex Training isn't enabled on that account | Email the account locator, organization name, and region shown by `cortex-training login` to `cortex-training@snowflake.com` to request activation. Login keeps a newly saved profile. Once enabled, run the displayed `cortex-training login NAME` command to finish setup |
| "Schema DB.SCHEMA is not found or not authorized" | The database or schema doesn't exist, or the role can't see it | `cortex-training login` offers to create a missing database (it shows the SQL and asks). For an existing one, an admin runs `GRANT USAGE ON DATABASE DB TO ROLE R` and `GRANT USAGE ON SCHEMA DB.SCHEMA TO ROLE R` |
| `003001` and "must have USE CORTEX TRAINING granted" | The role lacks the account privilege for creating jobs | An account admin runs `GRANT USE CORTEX TRAINING ON ACCOUNT TO ROLE R` |
| "CREATE EXPERIMENT privilege required on schema" | Each job creates an experiment; the role can't in that schema | An admin runs `GRANT CREATE EXPERIMENT ON SCHEMA DB.SCHEMA TO ROLE R` |
| "MODIFY privilege required on experiment" | The job joins an existing experiment the role can't change | Use a new experiment (omit `experiment_name`), or an admin grants `MODIFY` on that experiment |
| "has 2 profiles named NAME" | `connections.toml` names a profile twice, so Snowflake can't read the file | `cortex-training login` shows the fix and asks before renaming the extra copy |
| "profile 'NAME' … does not exist; known profiles: …" | A typo in `--connection`, or the profile file is in another folder | Check the name with `cortex-training status`; `profile_file` shows which file is read |
| "will be deprecated in a future release" | An older connection method (a JSON config, `--host`/`--pat`, or an old variable) | It still works. Suggest `cortex-training login --convert-legacy-config FILE`, or `cortex-training login` |

The full list of privileges per operation is in
[Access control](https://github.com/snowflakedb/cortex-training/blob/main/docs/reference/rest-api.md#37-access-control).


## A deployment owner can't read the backing job

For an existing PRODUCTION deployment, use `cortex-training model-deployment
list`, `cortex-training model-deployment describe SUPPORT_BOT`, and
`cortex-training model-deployment wait SUPPORT_BOT`. These commands use the
MODEL DEPLOYMENT's visibility, so job access isn't also needed. The list
includes the name and the full model name to send in a chat request.

The service still requires job access to drop by ID. When an owner lacks job
access, use `cortex-training model-deployment drop SUPPORT_BOT`. Don't grant
job access just to read or drop an existing named deployment.
`cortex-training model-deployment scale SUPPORT_BOT --replicas 3` also needs
job access, plus the ALTER privilege on the MODEL DEPLOYMENT; its error line
ends with the service's reason, such as "Scaling needs the ALTER privilege". If deployment
reads are disabled, the client falls back to visible jobs for list and ID
reads; name reads keep the service's feature-disabled error.
