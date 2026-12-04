# Custom SAML SSO

<Callout variant="gated-feature">
Custom SAML SSO is available on the <a href="/pricing">Team and Enterprise plans</a>. Visit <a href="/settings/plans">workspace settings</a> to upgrade.
</Callout>

You can configure custom SAML SSO for your Modal Workspace with any SAML 2.0 identity provider (IdP).

For provider-specific setup, see our [Okta SSO documentation](/docs/guide/okta-sso),
[Microsoft Entra SSO documentation](/docs/guide/entra-sso), or
[Google Workspace SSO documentation](/docs/guide/google-sso).

## Prerequisites

* A Workspace that's on a [Team or Enterprise](/pricing) plan
* The Workspace Owner or Workspace Manager Role in the Workspace you want to configure with SSO
* [Verified email domains](/docs/guide/domain-verification) for the users your IdP will provision
* Admin privileges for your identity provider

## Supported features

* Identity Provider (IdP) initiated SSO
* Service Provider (SP) initiated SSO
* Just-In-Time account provisioning

## Configuration

### Modal SAML settings

Configure your IdP with the following settings:

| Setting    | Value                                             |
| ---------- | ------------------------------------------------- |
| Entity ID  | `https://www.modal.com`                           |
| ACS URL    | `https://modal.com/api/okta/saml/sso/<workspace>` |
| NameID     | A unique, stable identifier for the user          |
| Signature  | Sign the assertion, not only the response         |
| RelayState | Leave empty                                       |

Replace `<workspace>` with your Modal Workspace name. If you later
[rename your Workspace](/docs/guide/workspaces#renaming-a-workspace), update
the ACS URL and the login URL below to the new name.

The ACS URL contains `okta` for every IdP.

### Required SAML attributes

Your IdP must send the following SAML attributes:

| Attribute | Description          |
| --------- | -------------------- |
| email     | User's email address |
| firstName | User's first name    |
| lastName  | User's last name     |

### Configuration steps

#### Step 1: Configure your IdP

1. Create a new SAML application in your identity provider
2. Set the Entity ID to `https://www.modal.com`
3. Set the ACS URL to `https://modal.com/api/okta/saml/sso/<workspace>` (replace `<workspace>` with your Workspace name)
4. Configure the required SAML attributes (email, firstName, lastName)
5. Set the NameID to a unique, stable identifier for the user
6. Ensure your IdP signs SAML assertions, not only the SAML response
7. Leave RelayState empty

#### Step 2: Link your Workspace to your IdP

If you haven't already, [verify a domain](/docs/guide/domain-verification)
before you link your Workspace.

1. Obtain the SAML Metadata URL from your IdP
2. Sign in to https://modal.com and open the [Identity & provisioning](/settings/workspace-management/identity-and-provisioning) page in your Workspace settings
3. Paste the Metadata URL in the input and click "Save"

If your IdP doesn't publish its metadata at a public `https://` URL, click
"Upload XML file" instead, and upload the file again whenever your IdP's signing
certificate changes.

#### Step 3: Test the integration

1. Assign users in your IdP
2. Test IdP-initiated SSO by clicking the Modal application in your IdP dashboard
3. Test SP-initiated SSO by visiting the login URL below

Users who already have a Modal account with the same email address get an email
to connect it. Connecting removes them from their other Workspaces.

#### Step 4: Read this before you enable "Require SSO"

Sign in to Modal through your IdP first. Modal won't let you enable "Require
SSO" until you have.

Enabling "Require SSO" signs out all members, and only members who sign in
through your IdP can then access the Workspace. Existing API tokens keep working
until you revoke them on the
[Member API tokens](/settings/tokens/member-tokens) page.

## Login URL

Users can start signing in to your Workspace from this URL. Replace
`<workspace>` with your Workspace name.

`https://modal.com/login/sso?workspace=<workspace>`
