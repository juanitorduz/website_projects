# Okta SSO

<Callout variant="gated-feature">
Okta SSO is available on the <a href="/pricing">Team and Enterprise plans</a>. Visit <a href="/settings/plans">workspace settings</a> to upgrade.
</Callout>

## Prerequisites

* A Workspace that's on a [Team or Enterprise](/pricing) plan
* The Workspace Owner or Workspace Manager Role in the Workspace you want to configure with Okta Single-Sign-On (SSO)
* [Verified email domains](/docs/guide/domain-verification) for the users your IdP will provision
* Admin privileges for your Okta Organization

## Supported features

* Identity Provider (IdP) initiated SSO
* Service Provider (SP) initiated SSO
* Just-In-Time account provisioning

For more information on the listed features, visit the
[Okta Glossary](https://help.okta.com/okta_help.htm?type=oie\&id=ext_glossary).

## Configuration

### Read this before you enable "Require SSO"

Sign in to Modal through Okta first. Modal won't let you enable "Require SSO"
until you have.

Enabling "Require SSO" signs out all members, and only members who sign in
through Okta can then access the Workspace. Existing API tokens keep working
until you revoke them on the
[Member API tokens](/settings/tokens/member-tokens) page.

### Configuration steps

#### Step 1: Add Modal app to Okta Applications

1. Sign in to your Okta admin dashboard

2. Navigate to the Applications tab and click "Browse App Catalog".
   ![Okta browse application](../../assets/docs/okta-browse-applications.png)

3. Select "Modal" and click "Done".

4. Select the "Sign On" tab and click "Edit".
   ![Okta sign on edit](../../assets/docs/okta-sign-on-edit.png)

5. Enter your Modal Workspace name in the "Workspace" field. Your Workspace
   name is shown under "Workspace name" on the
   [Identity & provisioning](/settings/workspace-management/identity-and-provisioning)
   page in your Workspace settings. If you later
   [rename your Workspace](/docs/guide/workspaces#renaming-a-workspace), update
   this field to the new name.
   ![Okta add workspace](../../assets/docs/okta-add-workspace-username.png)

6. Leave "Default Relay State" empty.

#### Step 2: Link your Workspace to Okta Modal application

If you haven't already, [verify a domain](/docs/guide/domain-verification)
before you link your Workspace.

1. Navigate to your application on the Okta Admin page.

2. Copy the Metadata URL from the Okta Admin Console (It's under the "Sign On"
   tab). ![Okta metadata url](../../assets/docs/okta-metadata-url.png)

3. Sign in to https://modal.com and open the [Identity & provisioning](/settings/workspace-management/identity-and-provisioning) page in your Workspace settings.

4. Paste the Metadata URL in the input and click "Save"

#### Step 3: Assign users / groups and test the integration

1. Navigate back to your Okta application on the Okta Admin dashboard.
2. Click on the "Assignments" tab and add the appropriate people or groups.

![Okta Assign Users](../../assets/docs/okta-assign-people.png)

3. To test the integration, sign in as one of the users you assigned in the previous step.
4. Click on the Modal application on the Okta Dashboard to initiate Single Sign-On.

Users who already have a Modal account with the same email address get an email
to connect it. Connecting removes them from their other Workspaces.

#### Notes

The following SAML attributes are used by the integration:

| Name      | Value          |
| --------- | -------------- |
| email     | user.email     |
| firstName | user.firstName |
| lastName  | user.lastName  |

## SP-initiated SSO

The sign-in process is initiated from https://modal.com/login/sso

1. Enter your Workspace name in the input
2. Click "Continue with SSO" to authenticate with Okta
