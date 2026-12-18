# Workspace


```python
class Workspace(modal.object.Object)
```


## hydrate

```python
hydrate(self, client=None)
```
Synchronize the local object with its identity on the Modal server.

It is rarely necessary to call this method explicitly, as most operations
will lazily hydrate when needed. The main use case is when you need to
access object metadata, such as its ID.

*Added in v0.72.39*: This method replaces the deprecated `.resolve()` method.

## name

```python
name(self)
```


## members


```python
members: WorkspaceMembersManager
```

Namespace with methods for managing the membership of a Workspace.


### members.list

```python
list(self)
```
Return the members of the Workspace.

**Examples:**

```python notest
members = modal.Workspace.from_context().members.list()
print([m.name for m in members])
```

## audit_logs


```python
audit_logs: WorkspaceAuditLogsManager
```

Namespace for reading [Workspace audit logs](https://modal.com/docs/guide/audit-logs).


### audit_logs.fetch

```python
fetch(self, query="", *, since=None, until=None, limit=None)
```
Fetch the Workspace's audit events, oldest-first.

Audit events record the sensitive actions that change a Workspace's state: who did
what, when, to which resource, and from where. Reading them requires the Enterprise
plan and either a Workspace Owner or Manager role, or a role that grants audit log
read access. See [the guide](https://modal.com/docs/guide/audit-logs) for more
information.

With no arguments, return the latest 100 events in the past seven days,
ordered oldest-first. Workspaces with fewer than 100 events in that window
return only those events.

A `since` or `until` datetime without a timezone is treated as local time. The range
between them is limited by the server, currently to seven days.

**Parameters**

<Parameter name="query" type="str" defaultValue="&quot;&quot;" description="Query selecting which events to return, e.g. `action:environment.create -status:failure`. Defaults to an empty string, which matches all events. See the query guide [here](https://modal.com/docs/guide/audit-logs#filtering)." />
<Parameter name="since" type="datetime | None" defaultValue="None" description="Inclusive start time. Defaults to seven days before `until`." />
<Parameter name="until" type="datetime | None" defaultValue="None" description="Exclusive end time. Defaults to now." />
<Parameter name="limit" type="int | None" defaultValue="None" description="Return the newest `limit` matching events in the interval; must be positive if provided. Defaults to 100 when `since` is omitted, or no limit (every event in the interval) when `since` is provided." />

**Usage**

```python notest
from datetime import datetime, timezone, UTC

ws = modal.Workspace.from_context()
latest_events = list(ws.audit_logs.fetch())  # defaults to latest 100 from past week
latest_500_events = list(ws.audit_logs.fetch(limit=500))  # latest 500 from past week

# latest 100 environment creations from past week, excluding failed attempts
environment_creation_events = list(ws.audit_logs.fetch("action:environment.create -status:failure"))

# latest 100 environment creations or deletions from past week
environment_change_events = list(ws.audit_logs.fetch("action:(environment.create OR environment.delete)"))

# return every event in range
start = datetime(2026, 10, 1, tzinfo=UTC)
end = datetime(2026, 10, 8, tzinfo=UTC)
first_week_of_october_events = list(ws.audit_logs.fetch(since=start, until=end))
```

### audit_logs.count

```python
count(self, query="", *, since, until=None)
```
Count the Workspace's audit events.

Audit events record the sensitive actions that change a Workspace's state: who did
what, when, to which resource, and from where. Reading them requires the Enterprise
plan and either a Workspace Owner or Manager role, or a role that grants audit log
read access. See [the guide](https://modal.com/docs/guide/audit-logs) for more
information.

An explicit `since` is required to select the start of the time range.

A `since` or `until` datetime without a timezone is treated as local time. The range
between them is limited by the server, currently to seven days.

**Parameters**

<Parameter name="query" type="str" defaultValue="&quot;&quot;" description="Query selecting which events to return, e.g. `action:environment.create -status:failure`. Defaults to an empty string, which matches all events. See the query guide [here](https://modal.com/docs/guide/audit-logs#filtering)." />
<Parameter name="since" type="datetime" description="Inclusive start time (required)." />
<Parameter name="until" type="datetime | None" defaultValue="None" description="Exclusive end time. Defaults to now." />

**Usage**

```python notest
from datetime import datetime, timedelta, timezone, UTC

ws = modal.Workspace.from_context()
start = datetime.now(UTC) - timedelta(days=7)
past_week_count = ws.audit_logs.count(since=start)

# environments created or deleted in the past week
environment_change_count = ws.audit_logs.count(
    "action:(environment.create OR environment.delete)", since=start
)

start = datetime(2026, 10, 1, tzinfo=UTC)
end = datetime(2026, 10, 8, tzinfo=UTC)
first_week_of_october_count = ws.audit_logs.count(since=start, until=end)
```

## from_context

```python
from_context(*, client=None)
```
Look up the Workspace associated with the current context.

This returns the Workspace that the active Modal credentials authenticate against
(i.e., your active profile or the `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` environment
variables). If called inside a Modal container, it returns the Workspace that the
container is running in.

## billing


```python
billing: WorkspaceBillingManager
```

Namespace for Workspace billing APIs.


### billing.rates

```python
rates(self)
```
Return current pricing rates for the given workspace.

**Returns**

A single mapping containing cost values. All values are reported as `decimal.Decimal`s.

### billing.report

```python
report(self, *, start, end=None, resolution="d", tag_names=None)
```
Return a cost report for all Workspace usage, broken down by object and time.

**Parameters**

<Parameter name="start" type="datetime" description="Start of the report, inclusive and rounded to the beginning of the interval. Must be in UTC or timezone-naive (interpreted as UTC)." />
<Parameter name="end" type="datetime | None" defaultValue="None" description="End of the report, exclusive. Must be in UTC or timezone-naive. Partial final intervals will be excluded from the report." />
<Parameter name="resolution" type="str" defaultValue="&quot;d&quot;" description="Resolution, e.g. &quot;d&quot; for daily or &quot;h&quot; for hourly." />
<Parameter name="tag_names" type="list[str] | None" defaultValue="None" description="List of tag names; each row will include the tag name and value in use for that object during the relevant time interval. Pass `[&quot;*&quot;]` to include all tags in the report." />

**Returns**

A list of `BillingReportItem` dataclasses. Each item reports the cost attributed to
a specific Modal object during a given time interval. Cost is further broken down by
the resource type that generated it (e.g. CPU, Memory, specific GPU usage). Note that
the specific resource types included in the breakdown are subject to change as Modal's
billing model evolves.

**See Also**

- [`modal billing report`](https://modal.com/docs/cli/latest/billing#modal-billing-report):
  A workspace report CLI that has convenience features around relative time range queries
  and JSON/CSV output.
- [`Environment.billing.report()`](https://modal.com/docs/sdk/py/latest/Environment#billingreport):
  An analogous report API that is scoped to a specific Environment.

### billing.summary

```python
summary(self, cycle=None)
```
Return a summary of workspace cost over a single billing cycle determined by `cycle`

**Parameters**

<Parameter name="cycle" type="str | datetime | None" defaultValue="None" description="Start of the summary, inclusive. Must be the first of a month, and must be in UTC or timezone-naive (interpreted as UTC). If provided as a string, it must either be formatted as an ISO 8601 month (YYYY-MM), or must be one of the convenience spellings &quot;this month&quot; or &quot;last month&quot;. If not provided, `cycle` defaults to the first of the current month (in which case a summary is generated for the current billing cycle)." />

**Returns**

A single `WorkspaceBillingSummary` dataclass containing the following fields:
- `metered_cost` representing cost before any adjustments,
- `billed_cost` representing the cost actually invoiced, including all adjustments,
- `adjustments` containing a breakdown of the adjustments that make up the difference
  between `metered_cost` and `billed_cost`. This can include discounts for free volume
  storage, adjustments due to plan credits, etc. The exact keys of this are subject to
  change as Modal's billing model evolves.
- `metered_cost_breakdown` containing a breakdown of that cost by the Modal resources
  that generated it. The exact keys of this are subject to change as Modal's billing
  model evolves.

All values are reported as `decimal.Decimal`s.

**See Also**

- [`modal billing summary`](https://modal.com/docs/cli/latest/billing#modal-billing-summary):
  A workspace summary CLI that has convenience features around relative time range queries.
- [`Environment.billing.summary()`](https://modal.com/docs/sdk/py/latest/Environment#billingsummary):
  An analogous summary API that is scoped to a specific Environment.

## proxy_tokens


```python
proxy_tokens: WorkspaceProxyTokenManager
```

Namespace with methods for managing the proxy tokens in a Workspace.

See [the guide](https://modal.com/docs/guide/webhook-proxy-auth) for more information on proxy tokens.


### proxy_tokens.create

```python
create(self, name="")
```
Create a new proxy token for the Workspace.

**Parameters**

<Parameter name="name" type="str" defaultValue="&quot;&quot;" description="An optional name to help identify the token." />

**Usage**

```python notest
token = modal.Workspace.from_context().proxy_tokens.create(name="production-webhooks")
print(token.token_id, token.token_secret)
```

### proxy_tokens.update

```python
update(self, proxy_token_id, *, name)
```
Update a proxy token in the Workspace.

An empty name removes the token's name.

**Parameters**

<Parameter name="proxy_token_id" type="str" description="The token ID (`wk-...`) to update." />
<Parameter name="name" type="str" description="The updated name for the token." />

**Usage**

```python notest
ws = modal.Workspace.from_context()
ws.proxy_tokens.update(token_id, name="production-webhooks")
```

### proxy_tokens.list

```python
list(self, environment_name=None)
```
List proxy tokens in the Workspace.

**Parameters**

<Parameter name="environment_name" type="Optional[str]" defaultValue="None" description="When provided, list only the tokens associated with this environment." />

**Usage**

```python notest
ws = modal.Workspace.from_context()

# List all proxy tokens in the Workspace
tokens = ws.proxy_tokens.list()
print([t.token_id for t in tokens])

# List only the proxy tokens associated with a specific Environment
env_tokens = ws.proxy_tokens.list(environment_name="prod")
```

### proxy_tokens.allow

```python
allow(self, proxy_token_id, environment_name)
```
Allow a proxy token to authenticate requests to a given Environment.

**Parameters**

<Parameter name="proxy_token_id" type="str" description="The token ID (`wk-...`) to operate on." />
<Parameter name="environment_name" type="str" description="The name of the environment to allow access to." />

**Usage**

```python notest
ws = modal.Workspace.from_context()
token = ws.proxy_tokens.create()
ws.proxy_tokens.allow(token.token_id, "prod")
```

### proxy_tokens.revoke

```python
revoke(self, proxy_token_id, environment_name)
```
Revoke a proxy token's access to a given Environment.

The proxy token is not deleted, and it will continue to authenticate requests to any
other Environments it is associated with.

**Parameters**

<Parameter name="proxy_token_id" type="str" description="The token ID (`wk-...`) to operate on." />
<Parameter name="environment_name" type="str" description="The name of the environment to revoke access from." />

**Usage**

```python notest
ws = modal.Workspace.from_context()
ws.proxy_tokens.revoke(token_id, "prod")
```

### proxy_tokens.delete

```python
delete(self, proxy_token_id)
```
Delete a proxy token from the Workspace.

This cannot be reverted. Any clients currently using the token will immediately
lose access to associated resources.

**Parameters**

<Parameter name="proxy_token_id" type="str" description="The token ID (`wk-...`) to delete." />

**Usage**

```python notest
modal.Workspace.from_context().proxy_tokens.delete(token_id)
```

## settings


```python
settings: WorkspaceSettingsManager
```

Namespace for Workspace settings APIs.


### settings.list

```python
list(self)
```
Return a the current workspace settings.

**Returns**

A `WorkspaceSettings` dataclass.

### settings.set

```python
set(self, name, value)
```
Set a workspace setting to a new value. Must be workspace manager or owner.

The following settings can be updated:

- image-builder-version: The image builder version determines the software included in our base images.
- default-environment: The default environment when the environment is omitted from SDK or CLI methods.

**Parameters**

<Parameter name="name" type="str" description="The name of the setting." />
<Parameter name="value" type="str" description="The new value of the setting." />

**Usage**

```python notest
modal.Workspace.from_context().settings.set("default-environment", "dev")
```

## service_users


```python
service_users: WorkspaceServiceUserManager
```

Namespace for managing Service Users in a Workspace.

See [the guide](https://modal.com/docs/guide/service-users) for more information about Service
Users.


### service_users.create

```python
create(self, name, *, expires_in)
```
Create a new Service User in the current workspace.

To call this function, you are required to have Manager permissions in the Workspace.

**Parameters**

<Parameter name="name" type="str" description="The name of the new Service User. Must consistent only of alphanumeric, &#x27;-&#x27;, or &#x27;_&#x27; characters." />
<Parameter name="expires_in" type="int | None" description="An expiration time, in seconds, after which the token will stop working. If `None`, the token will never expire." />

**Returns**

A `TokenData` dataclass containing the credentials for the Service User. Note that this
is the only time you will be able to view these credentials.

**Usage**

```python notest
ws = modal.Workspace.from_context()

# Creates a Service User named "test-service-user", whose credentials expire after one year.
service_user_token_data = ws.service_users.create(
    "test-service-user",
    expires_in=datetime.timedelta(days=365).total_seconds(),
)
```

### service_users.set_role

```python
set_role(self, service_user_name, environment_name, *, role)
```
Set the role of a specified Service User within an Environment.

To call this function, you are required to have Manager permissions in the Workspace.

**Parameters**

<Parameter name="service_user_name" type="str" description="The name of the Service User." />
<Parameter name="environment_name" type="str" description="The name of the Environment to which the Service User&#x27;s new role will apply." />
<Parameter name="role" type="str" description="The access level to grant this Service User." />

**Usage**

```python notest
ws = modal.Workspace.from_context()
# Grants Service User "test-service-user" the Viewer role in Environment "production"
ws.service_users.set_role("test-service-user", "production", role="viewer")

# Revokes access to "production" from Service User "test-service-user"
ws.service_users.set_role("test-service-user", "production", role="no-access")
```

### service_users.info

```python
info(self, name)
```
Get information about a specific Service User.

**Parameters**

<Parameter name="name" type="str" description="The name of the Service User to introspect." />

**Returns**

A `ServiceUserInfo` dataclass containing information about the Service User.

**Usage**

```python notest
ws = modal.Workspace.from_context()
service_user = ws.service_users.info("test-service-user")
```

### service_users.rotate

```python
rotate(self, *names, grace_period, expires_in, allow_missing=False)
```
Rotate the credentials associated with the specified Service User(s).

This function accepts multiple Service User names, making it useful for bulk token rotation
operations. Rotation is irreversible.

**Parameters**

<Parameter name="*names" type="str" description="The name(s) of any Service Users whose credentials you wish to rotate." />
<Parameter name="grace_period" type="int | None" description="A grace period, in seconds, during which any existing credentials will continue to be able to authenticate with Modal. Pass `None` or `0` to immediately revoke any existing credentials." />
<Parameter name="expires_in" type="int | None" description="An expiration time, in seconds, after which the newly created token will stop working. If `None`, the new token will never expire." />
<Parameter name="allow_missing" type="bool" defaultValue="False" description="If `True`, do not throw an exception if any of the Service User(s) do not exist." />

**Returns**

A dictionary mapping Service User names to `TokenData` dataclasses, containing the newly
created credentials for the corresponding Service User. Note that this is the only time
you will be able to view these credentials.

**Usage**

```python notest
ws = modal.Workspace.from_context()

# Rotates the credentials for a Service User named "test-service-user" with no grace period
service_user_token_data = ws.service_users.rotate(
    "test-service-user",
    grace_period=None,
    expires_in=datetime.timedelta(days=365).total_seconds(),
)
new_token_data = service_user_token_data["test-service-user"]

# Rotates the credentials for several Service Users at once, with a grace period of 10 minutes
service_user_token_data = ws.service_users.rotate(
    "user-1",
    "user-2",
    "user-3",
    grace_period=datetime.timedelta(minutes=10).total_seconds(),
    expires_in=datetime.timedelta(days=1).total_seconds(),
)
for name, token_data in service_user_token_data.items():
    print(name, token_data)
```

### service_users.list

```python
list(self)
```
List all Service Users in the current workspace.

**Returns**

A list of `ServiceUserInfo` dataclasses.

**Usage**

```python notest
ws = modal.Workspace.from_context()
for service_user in ws.service_users.list():
    print(service_user.name)
```

### service_users.delete

```python
delete(self, name, *, allow_missing=False)
```
Permanently delete a Service User.

**Parameters**

<Parameter name="name" type="str" description="The name of the Service User to delete." />
<Parameter name="allow_missing" type="bool" defaultValue="False" description="If `True`, do not throw an exception if the Service User does not exist." />

**Usage**

```python notest
ws = modal.Workspace.from_context()
ws.service_users.delete("test-service-user")
```

## member_tokens


```python
member_tokens: WorkspaceMemberTokenManager
```

Namespace for managing Member API Tokens in a Workspace.

```python
__init__(self, workspace)
```


### member_tokens.disable

```python
disable(self, *token_ids)
```
Disable member tokens in the specified Workspace.

If you are a Workspace Manager or Owner, you can use this method to disable any token in the
Workspace. Otherwise, you can only disable tokens that you have created. Disabled tokens cannot
be used to authenticate with Modal, but can be re-enabled at any point.

**Parameters**

<Parameter name="*token_ids" type="str" description="The ID(s) of any tokens you want to disable." />

**Usage**

```python notest
ws = modal.Workspace.from_context()
ws.member_tokens.disable("ak-0123456789abcdefghijkl", "ak-mnopqrstuvwxyz01234567")
```

**See Also**

- [`Workspace.member_tokens.enable()`](https://modal.com/docs/sdk/py/latest/Workspace#member_tokensenable):
  A function that re-enables a disabled token, so that it may be used again.
- [`modal workspace member-tokens disable`](https://modal.com/docs/cli/latest/workspace#modal-workspace-member-tokens-disable)
  Command-line equivalent to this function.

### member_tokens.enable

```python
enable(self, *token_ids)
```
Re-enable member tokens that have been disabled in the specified Workspace.

If you are a Workspace Manager or Owner, you can use this method to enable any token in the
Workspace. Otherwise, you can only enable tokens that you have created.

**Parameters**

<Parameter name="*token_ids" type="str" description="The ID(s) of any tokens you want to enable." />

**Usage**

```python notest
ws = modal.Workspace.from_context()
ws.member_tokens.enable("ak-0123456789abcdefghijkl", "ak-mnopqrstuvwxyz01234567")
```

**See Also**

- [`Workspace.member_tokens.disable()`](https://modal.com/docs/sdk/py/latest/Workspace#member_tokensdisable).
  A function that disables a token, so that it may not be used to authenticate with Modal.
- [`modal workspace member-tokens enable`](https://modal.com/docs/cli/latest/workspace#modal-workspace-member-tokens-enable)
  Command-line equivalent to this function.

### member_tokens.delete

```python
delete(self, *token_ids, allow_missing=False)
```
Delete member tokens in the specified Workspace.

If you are a Workspace Manager or Owner, you can use this method to delete any token in the
Workspace. Otherwise, you can only delete member tokens that you have created.

**Parameters**

<Parameter name="*token_ids" type="str" description="The ID(s) of the token(s) you would like to delete." />
<Parameter name="allow_missing" type="bool" defaultValue="False" description="If `True`, do not throw an exception if some of the tokens do not exist." />

**Returns**

A list of the tokens that were successfully deleted.

**Usage**

```python notest
ws = modal.Workspace.from_context()
ws.member_tokens.delete("ak-0123456789abcdefghijkl", "ak-mnopqrstuvwxyz01234567")
```

### member_tokens.list

```python
list(self)
```
List Member Tokens in the specified Workspace.

If you are a Manager or an Owner of this Workspace, this method will return a list of all the
Member Tokens in the Workspace. Otherwise, this method will only return the Tokens you have
created.

**Returns**

A list of `MemberTokenInfo` dataclasses.

**Usage**

```python notest
ws = modal.Workspace.from_context()
for member_token in ws.member_tokens.list():
    print(member_token)
```
